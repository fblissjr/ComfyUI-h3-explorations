"""Compact Jacobian Lens (`X-Ray` / `J-Lens`) and `Model2Vec` lexicon readout & synthesis on CPU."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save as save_safetensors_bytes

from .constants import ENCODER_DIM, NORM_MATCHED_TARGET, POST_REFINER_DIM

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = REPO_ROOT.parent.parent
DEFAULT_BUNDLE_REL = Path("models") / "j_lens" / "j_lens_h3.safetensors"
DEFAULT_LEXICON_REL = Path("models") / "j_lens" / "model2vec_h3_lexicon.safetensors"

DEFAULT_STEER_SCALE: float = 90.0
DEFAULT_MIN_LOGPROB: float = -11.5
DEFAULT_POST_REFINER_MEDIAN_ROW_NORM: float = 164.0
DEFAULT_ENCODER_MEDIAN_ROW_NORM: float = 292.3
DEFAULT_NEUTRAL_WORDS: tuple[str, ...] = (
    "natural", "normal", "standard", "realistic", "consistent", "ordinary", "typical", "steady",
)

AGAINST_PRESETS: dict[str, tuple[str, ...]] = {
    "neutral": DEFAULT_NEUTRAL_WORDS,
    "replace_human": ("human", "flesh", "skin", "person", "live-action", "realistic", "ordinary", "photograph"),
    "replace_live_action": ("live-action", "realistic", "human", "flesh", "ordinary", "photograph", "natural", "matte"),
    "replace_digital": ("digital", "modern", "clean", "sharp", "contemporary", "ordinary", "standard"),
}

_REPLACEMENT_CONCEPT_WORDS: frozenset[str] = frozenset(
    {
        "skeleton", "skeletal", "skull", "bones", "bone", "balloon", "inflatable", "latex",
        "rubber", "puppet", "muppet", "felt", "clay", "claymation", "plasticine", "origami",
        "paper", "cartoon", "anime", "robot", "automaton", "statue", "marble",
    }
)

_DEFAULT_RECIPES: dict[str, dict[str, Any]] = {
    "fl2va": {
        "checkpoint": {
            "file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "sha256": "58c5ffad5d9fe2c73a4fbf104d26b56f9ad81022ec3c4da034b85530173526dd",
        },
        "encoder": {
            "file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "sha256": "782eae85cd74cefa1578d8234613af9e612711e313ff7d9997f1bbeb3cf3c2ed",
        },
        "loras": [
            {
                "applied": "branch",
                "file": "pika_h3_flex_fl2va_svd995_bf16.safetensors",
                "sha256": "55f6a746f28759da7de2a13aeb4a89ae722d0b089cef2d98c5cbb66ac7fe0d2a",
                "strength": 1.0,
            }
        ],
    },
    "ref2va": {
        "checkpoint": {
            "file": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "sha256": "bbb0075520ef8b4ddfd5df75bb9bd63b6f87c7e0112bb89d070cd90660192b3d",
        },
        "encoder": {
            "file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "sha256": "782eae85cd74cefa1578d8234613af9e612711e313ff7d9997f1bbeb3cf3c2ed",
        },
        "loras": [
            {
                "applied": "branch",
                "file": "pika_h3_flex_ref2va_svd995_bf16.safetensors",
                "sha256": "8b21c673b45e2b743f117dd90b8636441c000194cf74a9c019402771e4618436",
                "strength": 1.0,
            }
        ],
    },
    "h3_image": {
        "checkpoint": {
            "file": "minimax_h3_image_pruned_int8_convrot.safetensors",
            "sha256": "7fe10961d0805bc75b283ee6c7b2de4390159d90dd738025ec1e4584412df162",
        },
        "encoder": {
            "file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "sha256": "782eae85cd74cefa1578d8234613af9e612711e313ff7d9997f1bbeb3cf3c2ed",
        },
        "loras": [],
    },
}

_SHORT_WORD_FALLBACKS: dict[str, tuple[str, ...]] = {
    "ice": ("frozen", "frost", "crystalline"),
    "icy": ("frozen", "frost", "colder"),
    "fog": ("mist", "haze", "cloudy"),
    "wet": ("soaked", "damp", "rain"),
    "dry": ("dusty", "outdoor", "desert"),
    "old": ("older", "vintage", "dated"),
    "new": ("modern", "fresh", "recent"),
    "dim": ("dark", "shadow", "faint"),
    "hot": ("warm", "heated", "fiery"),
    "red": ("crimson", "scarlet", "ruby"),
    "raw": ("gritty", "rough", "coarse"),
    "8-bit": ("pixel", "arcade", "console", "cartridge"),
    "8bit": ("pixel", "arcade", "console", "cartridge"),
    "16-bit": ("pixel", "arcade", "console", "cartridge"),
    "led": ("neon", "glowing", "matrix", "laser"),
    "leds": ("neon", "glowing", "matrix", "laser"),
    "crt": ("monitor", "screen", "analog", "static"),
    "vhs": ("tape", "cassette", "analog", "video"),
    "cgi": ("digital", "rendered", "synthetic", "computer"),
    "sfx": ("sound", "acoustic", "noise", "echo"),
    "xray": ("skeleton", "bones", "skull", "translucent"),
    "x-ray": ("skeleton", "bones", "skull", "translucent"),
    "cyberpunk": ("neon", "punk", "digital", "matrix", "electric"),
    "strobe": ("flashing", "neon", "disco", "lights"),
    "automaton": ("mechanical", "robot", "brass", "clock", "gears"),
    "chiptune": ("arcade", "electronic", "melody", "console"),
    "synth": ("electronic", "neon", "melody"),
    "victorian": ("antique", "brass", "vintage", "classic"),
    "squeak": ("pitched", "whistle", "piercing", "rubbing", "rubber"),
    "squeaking": ("pitched", "whistle", "piercing", "rubbing", "rubber"),
    "squeaky": ("pitched", "whistle", "piercing", "rubbing", "rubber"),
    "steampunk": ("clock", "brass", "steam", "gears", "copper", "mechanical", "antique"),
    "clockwork": ("clock", "brass", "gear", "gears", "mechanical", "copper"),
    "claymation": ("clay", "puppet", "miniature", "cartoon"),
    "stop-motion": ("clay", "puppet", "miniature", "frame"),
    "watercolor": ("painted", "brush", "canvas", "color"),
    "origami": ("paper", "folded", "fold", "sharp", "flat", "crafted"),
    "muppet": ("felt", "puppet", "cloth", "soft"),
    "plasticine": ("clay", "puppet", "miniature", "shaped"),
    "halation": ("glow", "glowing", "vintage", "film", "grain"),
    "pyrotechnics": ("sparks", "fireworks", "fiery", "bright"),
    "kodachrome": ("vintage", "film", "grain", "warm", "vivid"),
    "anamorphic": ("wide", "cinematic", "lens", "horizontal"),
    "cyanotype": ("blue", "vintage", "archival", "stark"),
    "monochrome": ("black", "white", "gray", "silver", "stark"),
    "reverb": ("reverberation", "echo", "cathedral", "acoustic"),
    "16mm": ("vintage", "film", "grain", "faded"),
    "35mm": ("film", "grain", "cinematic", "silver"),
    "asmr": ("whisper", "soft", "close", "intimate"),
    "verdigris": ("copper", "green", "aged", "brass"),
    "darkroom": ("crimson", "shadow", "dark", "film"),
    "bioluminescent": ("glowing", "glow", "neon", "blue"),
    "gelatin": ("silver", "film", "archival", "grain"),
    "sunlit": ("sunlight", "sunny", "bright", "daylight", "warm"),
    "tungsten": ("warm", "amber", "indoor", "lighting", "glow"),
    "cat": ("cats", "kitten", "animal"),
    "dog": ("dogs", "canine", "puppy"),
    "live-action": ("realistic", "photograph", "real", "human", "person", "flesh"),
}

_PROMPT_RECEPTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "integrated", "multimodal", "description", "detailed", "summary", "overall", "soundscape",
        "non", "diegetic", "music", "subject", "definitions", "cinematic", "documentary", "shot",
        "shots", "frame", "frames", "framed", "framing", "camera", "lens", "wide", "medium",
        "close", "close-up", "medium-wide", "medium-close", "two-shot", "overhead", "steady",
        "static", "tripod", "handheld", "slow", "fast", "speed", "amplitude", "small", "large",
        "take", "second", "seconds", "cuts", "cut", "opens", "opening", "holds", "holding", "pans",
        "tilts", "tracks", "tracking", "zooms", "zoom", "pushes", "pulls", "continuous", "vocal",
        "produces", "sound", "on-screen", "off-screen", "the", "and", "with", "into", "from",
        "over", "under", "that", "this", "his", "her", "their", "she", "him", "they", "them",
        "its", "very", "while", "through", "across", "down", "onto", "toward", "towards", "for",
        "are", "was", "were", "has", "have", "had", "one", "two", "both", "each", "out", "off",
        "once", "else", "whole", "along", "behind", "above", "below", "between", "before", "after",
        "slightly",
    }
)

_SUBJECT_STOPWORDS: frozenset[str] = _PROMPT_RECEPTOR_STOPWORDS | frozenset(
    {
        "inside", "outside", "night", "late-night", "daylit", "daylight", "afternoon", "morning",
        "evening", "shallow", "depth", "field", "low-key", "high-contrast", "lighting", "practical",
        "motivated", "exact", "layout", "wardrobe", "props", "shown", "target", "video", "source",
        "reference", "references", "referenced", "picture", "pictures", "align", "aligns", "mark",
        "style", "look", "captures", "unfolds", "begins", "starts", "beginning", "position",
        "stands", "sits", "walks", "walking", "steps", "watches", "straight", "thirties", "forties",
        "twenties", "fifties", "sixties", "low", "even", "quick", "delivery", "unhurried",
        "phrasing", "hoarse", "quietly", "sings", "says", "speaks", "himself", "herself", "three",
        "more", "round", "no", "people", "present", "appear", "appears",
    }
)

_B_SIDE_STOPLIST: frozenset[str] = frozenset(
    {
        "about", "above", "aboard", "across", "after", "against", "along", "amid", "among", "and",
        "are", "around", "baseline", "baselines", "behind", "below", "beneath", "beside", "between",
        "beyond", "but", "camera", "can", "close", "did", "dressed", "during", "every", "everyday",
        "first", "five", "for", "frame", "framed", "frames", "friends", "from", "front", "full",
        "group", "had", "has", "having", "her", "him", "his", "holding", "how", "inside", "into",
        "its", "large", "length", "let", "light", "lined", "long", "man", "may", "medium", "men",
        "moving", "near", "neutral", "new", "non", "nor", "not", "now", "off", "old", "one", "onto",
        "ordinary", "other", "our", "out", "outside", "over", "own", "people", "per", "person",
        "plain", "put", "rotated", "say", "scene", "seated", "second", "seconds", "see", "set",
        "setting", "she", "short", "shot", "sit", "small", "standing", "style", "take", "tall",
        "ten", "the", "their", "them", "there", "these", "they", "this", "through", "too", "top",
        "toward", "trimmed", "two", "under", "upon", "use", "using", "via", "video", "waiting",
        "walking", "was", "way", "wearing", "where", "which", "while", "who", "why", "wide", "with",
        "within", "without", "woman", "world", "yet", "you",
    }
)

_NP_MODIFIER_RE = re.compile(
    r"\b(?:in|with|wearing|dressed|at|on|by|under|behind|near|beside|across|from|into|onto|toward|"
    r"towards|along|through|over|between|holding|carrying|standing|sitting|leaning|walking|running|"
    r"playing|looking|watching|facing|confronting|preserving|raising|lifting|turning|reaching|whose|"
    r"who|that|which|keeps|holds|shakes|trucks|reads|turns|pushes|pulls|tilts|pans|tracks|rolls|"
    r"moves|opens|begins|starts|ends|aligns|captures|unfolds|sits|stands|walks|rests|salutes|spins|bellows)\b",
    flags=re.IGNORECASE,
)
_MEDIUM_KEYWORDS: tuple[str, ...] = (
    "live-action", "stop-motion", "claymation", "animation", "animated", "watercolor", "anime", "cartoon",
)

_BUNDLE_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}
_LEXICON_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_mtime_ns), int(st.st_size))


def invalidate_caches() -> None:
    _LEXICON_CACHE.clear()
    _BUNDLE_CACHE.clear()


def default_model2vec_lexicon_path() -> Path:
    env_override = os.environ.get("H3_MODEL2VEC_LEXICON", "").strip()
    if env_override:
        return Path(env_override).resolve()
    store_env = os.environ.get("H3_MODEL_STORE", "").strip()
    if store_env:
        cand_store = (Path(store_env) / "j_lens" / "model2vec_h3_lexicon.safetensors").resolve()
        if cand_store.is_file():
            return cand_store
    fp_mod = sys.modules.get("folder_paths")
    models_root = getattr(fp_mod, "models_dir", None) if fp_mod is not None else None
    if models_root:
        cand = (Path(models_root) / "j_lens" / "model2vec_h3_lexicon.safetensors").resolve()
        if cand.is_file():
            return cand
    return (COMFY_ROOT / DEFAULT_LEXICON_REL).resolve()


def load_model2vec_lexicon(lexicon_path: str | os.PathLike | None = None) -> dict[str, Any] | None:
    path = Path(lexicon_path).resolve() if lexicon_path is not None else default_model2vec_lexicon_path()
    sig = _file_sig(path)
    if sig is None or not path.is_file() or not os.access(path, os.R_OK):
        _LEXICON_CACHE.pop(path, None)
        return None
    cached = _LEXICON_CACHE.get(path)
    if cached is not None and cached[0] == sig:
        return cached[1]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "h3_model2vec_lexicon_v1":
            _LEXICON_CACHE.pop(path, None)
            return None
        terms: list[str] = json.loads(meta["terms_json"])
        raw_cats = meta.get("categories_json")
        categories: list[str] = json.loads(raw_cats) if raw_cats else []
        term_to_idx: dict[str, int] = {}
        for idx, t in enumerate(terms):
            exact = str(t).strip().lower()
            if exact and exact not in term_to_idx:
                term_to_idx[exact] = idx
        for idx, t in enumerate(terms):
            exact = str(t).strip().lower()
            if not exact:
                continue
            for alias in (re.sub(r"[-_]+", " ", exact).strip(), re.sub(r"[^a-z0-9]+", " ", exact).strip()):
                if alias and alias not in term_to_idx:
                    term_to_idx[alias] = idx
        payload: dict[str, Any] = {
            "path": str(path),
            "terms": terms,
            "categories": categories,
            "term_to_idx": term_to_idx,
        }
        for key in f.keys():
            payload[key] = f.get_tensor(key).to(dtype=torch.float32)
    _LEXICON_CACHE[path] = (sig, payload)
    return payload


def default_bundle_path() -> Path:
    for env_key in ("H3_J_LENS_PATH", "H3_J_LENS_BUNDLE"):
        env_override = os.environ.get(env_key, "").strip()
        if env_override:
            return Path(env_override).resolve()
    fp_mod = sys.modules.get("folder_paths")
    models_root = getattr(fp_mod, "models_dir", None) if fp_mod is not None else None
    if models_root:
        cand = (Path(models_root) / "j_lens" / "j_lens_h3.safetensors").resolve()
        if cand.is_file():
            return cand
    return (COMFY_ROOT / DEFAULT_BUNDLE_REL).resolve()


def bundle_available(bundle_path: str | os.PathLike | None = None) -> bool:
    path = Path(bundle_path).resolve() if bundle_path is not None else default_bundle_path()
    return path.is_file() and os.access(path, os.R_OK)


def load_j_lens_bundle(bundle_path: str | os.PathLike | None = None) -> dict[str, Any]:
    path = Path(bundle_path).resolve() if bundle_path is not None else default_bundle_path()
    sig = _file_sig(path)
    if sig is None or not path.is_file():
        _BUNDLE_CACHE.pop(path, None)
        raise FileNotFoundError(
            f"J-Lens operator bundle not found at {path.name} (expected under models/j_lens/j_lens_h3.safetensors)"
        )
    if not os.access(path, os.R_OK):
        _BUNDLE_CACHE.pop(path, None)
        raise PermissionError(
            f"J-Lens operator bundle at {path.name} is not readable; run chmod 0664 on models/j_lens/j_lens_h3.safetensors"
        )
    cached = _BUNDLE_CACHE.get(path)
    if cached is not None and cached[0] == sig:
        return cached[1]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "h3_j_lens_v1":
            _BUNDLE_CACHE.pop(path, None)
            raise ValueError(
                f"Unsupported J-Lens bundle format {meta.get('format')!r} in {path.name}; expected 'h3_j_lens_v1'"
            )
        words = json.loads(meta["vocab_words_json"])
        m_union = f.get_tensor("M_union").to(dtype=torch.float32)
        valid_pos = f.get_tensor("valid_pos_in_union").to(dtype=torch.long)
        m_valid = m_union[valid_pos]
        m_centered = F.normalize(m_valid - m_valid.mean(dim=0, keepdim=True), dim=-1)
        word_to_idxs: dict[str, list[int]] = {}
        for idx_i, w_str in enumerate(words):
            word_to_idxs.setdefault(w_str.lower(), []).append(idx_i)
        sigma_p030 = (
            f.get_tensor("Sigma_49_p030").to(dtype=torch.float32)
            if "Sigma_49_p030" in f.keys()
            else torch.eye(ENCODER_DIM, dtype=torch.float32)
        )
        cloze_base = f.get_tensor("cloze_base_union").to(dtype=torch.float32)
        piece_weights = torch.sigmoid(
            (torch.log_softmax(cloze_base, dim=-1)[:, valid_pos].max(dim=0).values + 11.5) / 2.0
        )
        bundle = {
            "path": str(path),
            "words": words,
            "word_to_idxs": word_to_idxs,
            "M_union": m_union,
            "M_centered": m_centered,
            "piece_weights": piece_weights,
            "Sigma_49_p030": sigma_p030,
            "cloze_base_union": cloze_base,
            "valid_pos_in_union": valid_pos,
            "valid_idx": f.get_tensor("valid_idx").to(dtype=torch.long),
            "union_idx": f.get_tensor("union_idx").to(dtype=torch.long),
            "J_49_to_63": f.get_tensor("J_49_to_63").to(dtype=torch.float32),
            "J_ref_ref2va": f.get_tensor("J_ref_ref2va").to(dtype=torch.float32),
            "J_ref_fl2va": f.get_tensor("J_ref_fl2va").to(dtype=torch.float32),
            "J_wiener_ref2va": f.get_tensor("J_wiener_ref2va").to(dtype=torch.float32),
            "J_wiener_fl2va": f.get_tensor("J_wiener_fl2va").to(dtype=torch.float32),
        }
        for opt_k in ("J_ref_h3_image", "J_wiener_h3_image", "J_ref_fl2va_base", "J_wiener_fl2va_base"):
            if opt_k in f.keys():
                bundle[opt_k] = f.get_tensor(opt_k).to(dtype=torch.float32)
    _BUNDLE_CACHE[path] = (sig, bundle)
    return bundle


def _canonical_synth_family(family: str) -> str:
    fam_l = str(family or "").lower().replace("-", "_")
    if "ph3_image" in fam_l or "p_h3_image" in fam_l or "fl2va_base" in fam_l:
        return "fl2va_base"
    if "h3_image" in fam_l:
        return "h3_image"
    if "ref2va" in fam_l:
        return "ref2va"
    return "fl2va"


def _select_j_ref(bundle: Mapping[str, Any], family: str) -> torch.Tensor:
    canon = _canonical_synth_family(family)
    if canon == "fl2va_base":
        return bundle["J_ref_fl2va_base"] if "J_ref_fl2va_base" in bundle else bundle["J_ref_fl2va"]
    if canon == "h3_image":
        return bundle["J_ref_h3_image"] if "J_ref_h3_image" in bundle else bundle["J_ref_ref2va"]
    if canon == "ref2va":
        return bundle["J_ref_ref2va"]
    return bundle["J_ref_fl2va"]


def _select_j_wiener(bundle: Mapping[str, Any], family: str) -> torch.Tensor:
    canon = _canonical_synth_family(family)
    if canon == "fl2va_base":
        return bundle["J_wiener_fl2va_base"] if "J_wiener_fl2va_base" in bundle else bundle["J_wiener_fl2va"]
    if canon == "h3_image":
        return bundle["J_wiener_h3_image"] if "J_wiener_h3_image" in bundle else bundle["J_wiener_ref2va"]
    if canon == "ref2va":
        return bundle["J_wiener_ref2va"]
    return bundle["J_wiener_fl2va"]


def select_source_j_wiener_key(
    bundle: Mapping[str, Any],
    vec_family: str,
    metadata: Mapping[str, Any] | None = None,
) -> str | None:
    """Return the exact `J_wiener_*` key for a `fl2va` or `ref2va` vector, or `None` (`fasth3` / missing)."""
    if vec_family not in ("fl2va", "ref2va"):
        return None
    recipe = metadata.get("recipe") if isinstance(metadata, Mapping) else None
    vec_loras = recipe.get("loras") if isinstance(recipe, Mapping) else None
    if vec_family == "ref2va":
        jw_key = "J_wiener_ref2va"
    elif isinstance(vec_loras, list) and len(vec_loras) == 0 and "J_wiener_fl2va_base" in bundle:
        jw_key = "J_wiener_fl2va_base"
    else:
        jw_key = "J_wiener_fl2va"
    return jw_key if jw_key in bundle else None


def project_step_vector_to_h3_image(
    vec_pr: torch.Tensor,
    *,
    v_enc: torch.Tensor | None,
    metadata: Mapping[str, Any] | None,
    vec_family: str,
    bundle: Mapping[str, Any],
) -> torch.Tensor:
    """Project a cross-family `fl2va`/`ref2va`/`fasth3` 1D step vector into `h3_image` `5376`-D space."""
    if vec_family not in ("fl2va", "ref2va", "fasth3") or "J_ref_h3_image" not in bundle:
        return vec_pr
    j_ref64 = bundle["J_ref_h3_image"].detach().to(device="cpu", dtype=torch.float64)
    if v_enc is not None:
        ve64 = v_enc.detach().to(device="cpu", dtype=torch.float64).flatten()
        ve_nrm = float(torch.linalg.vector_norm(ve64).item())
        if ve_nrm > 1e-12 and ve64.numel() == j_ref64.shape[1]:
            pts = metadata.get("points") if isinstance(metadata, Mapping) else None
            pts_enc = pts.get("encoder") if isinstance(pts, Mapping) else None
            enc_raw_norm = (
                float(pts_enc["raw_norm"])
                if isinstance(pts_enc, Mapping) and float(pts_enc.get("raw_norm", 0.0) or 0.0) > 1e-9
                else float(NORM_MATCHED_TARGET)
            )
            return (j_ref64 @ ((ve64 / ve_nrm) * enc_raw_norm)).to(dtype=torch.float32).contiguous()
    jw_key = select_source_j_wiener_key(bundle, vec_family, metadata)
    if jw_key is not None:
        v_src64 = vec_pr.detach().to(device="cpu", dtype=torch.float64).flatten()
        src_nrm = float(torch.linalg.vector_norm(v_src64).item())
        j_win64 = bundle[jw_key].detach().to(device="cpu", dtype=torch.float64)
        if src_nrm > 1e-12 and v_src64.numel() == j_win64.shape[1]:
            mapped64 = j_ref64 @ (j_win64 @ v_src64)
            map_nrm = float(torch.linalg.vector_norm(mapped64).item())
            if math.isfinite(map_nrm) and map_nrm > 1e-12:
                return (mapped64 * (src_nrm / map_nrm)).to(dtype=torch.float32).contiguous()
    return vec_pr


def transport_erasure_to_h3_image(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, Any] | None,
    *,
    vec_family: str,
    target_norm: float = NORM_MATCHED_TARGET,
    bundle: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, str] | None:
    """Transport prompt-centered `fl2va`/`ref2va` post-refiner `(erasure.vr, erasure.diag[, erasure.mu_d])`
    into `h3_image` `5376`-D space via `J_ref_h3_image @ J_wiener_<src>` + sign-preserving reduced QR.

    Returns `(vr_img, diag_img, mu_d_img, jw_key)` or `None` when the vector is `fasth3` (partial-refiner
    LoRA with no `J_wiener_fasth3`), carries affine `vision_tokens` `erasure.mu_a`, or lacks `j_lens_h3`.
    """
    if "erasure.mu_a" in tensors:
        return None
    if "erasure.vr" not in tensors or "erasure.diag" not in tensors:
        return None
    if bundle is None:
        if not bundle_available():
            return None
        b = load_j_lens_bundle()
    else:
        b = bundle
    if "J_ref_h3_image" not in b:
        return None
    jw_key = select_source_j_wiener_key(b, vec_family, metadata)
    if jw_key is None:
        return None

    vr_src64 = tensors["erasure.vr"].detach().to(device="cpu", dtype=torch.float64)
    diag_src64 = tensors["erasure.diag"].detach().to(device="cpu", dtype=torch.float64).flatten().clamp(0.0, 1.0)
    if vr_src64.ndim != 2 or vr_src64.shape[1] != POST_REFINER_DIM:
        return None
    r_use = min(int(vr_src64.shape[0]), int(diag_src64.numel()))
    if r_use < 1:
        return None

    j_ref64 = b["J_ref_h3_image"].detach().to(device="cpu", dtype=torch.float64)
    j_win64 = b[jw_key].detach().to(device="cpu", dtype=torch.float64)
    # Associative two-step projection `(V_r @ J_wiener^T) @ J_ref^T` avoids a 5376x5376 matrix build.
    vr_mapped64 = (vr_src64[:r_use] @ j_win64.T) @ j_ref64.T
    q_mat, r_mat = torch.linalg.qr(vr_mapped64.T, mode="reduced")
    r_diag = torch.diagonal(r_mat)
    keep = torch.abs(r_diag) > 1e-7
    if not bool(keep.any()):
        return None
    signs = torch.where(r_diag[keep] < 0.0, -1.0, 1.0)
    vr_img32 = (q_mat[:, keep] * signs.unsqueeze(0)).T.to(dtype=torch.float32).contiguous()
    diag_img32 = diag_src64[:r_use][keep].to(dtype=torch.float32).contiguous()

    mu_img32: torch.Tensor | None = None
    if "erasure.mu_d" in tensors:
        mu_src64 = tensors["erasure.mu_d"].detach().to(device="cpu", dtype=torch.float64).flatten()
        if mu_src64.numel() == j_win64.shape[1]:
            mu_mapped64 = j_ref64 @ (j_win64 @ mu_src64)
            mu_nrm = float(torch.linalg.vector_norm(mu_mapped64).item())
            if math.isfinite(mu_nrm) and mu_nrm > 1e-12:
                eff_target = (
                    float(target_norm)
                    if (math.isfinite(float(target_norm)) and float(target_norm) > 1e-9)
                    else float(NORM_MATCHED_TARGET)
                )
                mu_img32 = (mu_mapped64 * (eff_target / mu_nrm)).to(dtype=torch.float32).contiguous()
    return vr_img32, diag_img32, mu_img32, jw_key


def orthogonal_hold_basis(holds: torch.Tensor | Sequence[torch.Tensor], dim: int) -> torch.Tensor:
    if isinstance(holds, torch.Tensor):
        h_mat = holds.detach().to(device="cpu", dtype=torch.float64)
        if h_mat.ndim == 1:
            h_mat = h_mat.unsqueeze(0)
        elif h_mat.ndim != 2:
            raise ValueError(f"holds tensor must be 1D or 2D, got shape {tuple(h_mat.shape)}")
    else:
        rows = []
        for h in holds:
            t = h.detach().to(device="cpu", dtype=torch.float64).flatten()
            if t.numel() != dim:
                raise ValueError(f"hold vector dimension {t.numel()} does not match target dim {dim}")
            norm = float(torch.linalg.vector_norm(t).item())
            if norm > 1e-12:
                rows.append(t / norm)
        if not rows:
            return torch.zeros((0, dim), dtype=torch.float64)
        h_mat = torch.stack(rows, dim=0)
    if h_mat.shape[0] == 0:
        return torch.zeros((0, dim), dtype=torch.float64)
    if h_mat.shape[1] != dim:
        raise ValueError(f"holds basis width {h_mat.shape[1]} does not match target dim {dim}")
    norms = torch.linalg.vector_norm(h_mat, dim=1)
    keep = norms > 1e-12
    if not bool(keep.any()):
        return torch.zeros((0, dim), dtype=torch.float64)
    unit_rows = h_mat[keep] / norms[keep].unsqueeze(1)
    q, r = torch.linalg.qr(unit_rows.T, mode="reduced")
    rank_mask = torch.abs(torch.diagonal(r)) > 1e-7
    return q[:, rank_mask].T.contiguous()


def apply_soft_holds(
    vec: torch.Tensor,
    holds: torch.Tensor | Sequence[torch.Tensor] | None,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Advisory soft/exact projection `v - alpha * Q^T (Q v)` for `alpha` in `[0.0, 2.0]`."""
    v64 = vec.detach().to(device="cpu", dtype=torch.float64).flatten()
    if holds is None or float(alpha) == 0.0:
        return v64.to(dtype=torch.float32)
    a = float(alpha)
    if not (0.0 <= a <= 2.0):
        raise ValueError(f"alpha must be in [0.0, 2.0], got {alpha}")
    basis = orthogonal_hold_basis(holds, v64.numel())
    if basis.shape[0] == 0:
        return v64.to(dtype=torch.float32)
    return (v64 - a * (basis.T @ (basis @ v64))).to(dtype=torch.float32)


def _parse_word_list(words: str | Sequence[str] | None) -> list[str]:
    if words is None:
        return []
    if isinstance(words, str):
        raw = [w.strip().lower() for part in words.split(",") for w in part.split()]
    else:
        raw = [w.strip().lower() for item in words for part in str(item).split(",") for w in part.split()]
    return [w for w in raw if w]


def _resolve_word_indices(
    word_list: Sequence[str], word_to_idxs: Mapping[str, list[int]]
) -> tuple[list[int], list[str], list[str]]:
    matched_ids: list[int] = []
    matched_words: list[str] = []
    unmatched_words: list[str] = []
    for w in word_list:
        ids = word_to_idxs.get(w)
        if ids:
            matched_ids.extend(ids)
            matched_words.append(w)
            continue
        if w in _SHORT_WORD_FALLBACKS:
            fb_ids = [i for fb in _SHORT_WORD_FALLBACKS[w] for i in word_to_idxs.get(fb, ())]
            if fb_ids:
                matched_ids.extend(fb_ids)
                matched_words.append(w)
                continue
        if " " in w:
            sub_tokens = [
                tok.strip("-")
                for tok in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]*", w)
                if len(tok.strip("-")) >= 3 and tok.strip("-").lower() not in _PROMPT_RECEPTOR_STOPWORDS
            ]
            if sub_tokens:
                sub_ids, _, _ = _resolve_word_indices(sub_tokens, word_to_idxs)
                if sub_ids:
                    matched_ids.extend(sub_ids)
                    matched_words.append(w)
                    continue
        comp_ids: list[int] = []
        if "-" in w:
            parts = [p for p in w.split("-") if len(p) >= 3]
            if parts and all(p in word_to_idxs for p in parts):
                for p in parts:
                    comp_ids.extend(word_to_idxs[p])
        if not comp_ids and len(w) >= 7:
            for k in range(3, len(w) - 2):
                left, right = w[:k], w[k:]
                if left in word_to_idxs and right in word_to_idxs:
                    comp_ids.extend(word_to_idxs[left])
                    comp_ids.extend(word_to_idxs[right])
                    break
        if comp_ids:
            matched_ids.extend(comp_ids)
            matched_words.append(w)
            continue
        stem_ids: list[int] = []
        for suffix in ("ated", "ized", "ting", "ing", "ial", "ic", "al", "ed", "ly", "es", "y", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                stem = w[: -len(suffix)]
                if stem in word_to_idxs:
                    stem_ids.extend(word_to_idxs[stem])
                    break
                if len(stem) >= 5 and stem[:-1] in word_to_idxs:
                    stem_ids.extend(word_to_idxs[stem[:-1]])
                    break
                if (stem + "e") in word_to_idxs:
                    stem_ids.extend(word_to_idxs[stem + "e"])
                    break
                cands_stem = [
                    i for vw, ilist in word_to_idxs.items()
                    if vw.startswith(stem) and len(vw) <= len(stem) + 4 for i in ilist
                ]
                if cands_stem:
                    stem_ids.extend(cands_stem)
                    break
        if stem_ids:
            matched_ids.extend(stem_ids)
            matched_words.append(w)
            continue
        cands = [
            i for vw, ilist in word_to_idxs.items()
            if len(w) >= 4 and vw.startswith(w) and len(vw) <= len(w) + 2 for i in ilist
        ]
        if cands:
            matched_ids.extend(cands)
            matched_words.append(w)
        else:
            unmatched_words.append(w)
    return matched_ids, matched_words, unmatched_words


def _mean_word_direction(
    word_list: Sequence[str],
    word_to_idxs: Mapping[str, list[int]],
    m_centered: torch.Tensor,
    piece_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[int], list[str], list[str]]:
    all_ids: list[int] = []
    matched_words: list[str] = []
    unmatched_words: list[str] = []
    word_vecs: list[torch.Tensor] = []
    for w in word_list:
        w_ids, w_m, w_u = _resolve_word_indices([w], word_to_idxs)
        if w_ids:
            all_ids.extend(w_ids)
            matched_words.extend(w_m)
            rows = m_centered[w_ids]
            if piece_weights is not None and len(w_ids) > 1:
                pw = piece_weights[w_ids].unsqueeze(-1)
                w_vec = (rows * pw).sum(dim=0) / pw.sum().clamp_min(1e-8)
            else:
                w_vec = rows.mean(dim=0)
            word_vecs.append(F.normalize(w_vec, dim=0))
        else:
            unmatched_words.extend(w_u)
    if not word_vecs:
        return torch.empty(0), all_ids, matched_words, unmatched_words
    return F.normalize(torch.stack(word_vecs, dim=0).mean(dim=0), dim=0), all_ids, matched_words, unmatched_words


def assess_steering_readiness(
    v_pr: torch.Tensor | None = None,
    *,
    v_enc: torch.Tensor | None = None,
    readout: Mapping[str, Any] | None = None,
    pos_words: Sequence[str] | None = None,
    neg_words: Sequence[str] | None = None,
    is_unigram_synthesis: bool = False,
    family: str = "fl2va",
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Advisory X-Ray readiness telemetry (zero refusal gates, zero fuzzy tier labels)."""
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    if readout is None:
        if v_pr is not None:
            readout = decode_vector(v_pr, space="post_refiner", family=family, bundle=b)
        elif v_enc is not None:
            readout = decode_vector(v_enc, space="encoder", family=family, bundle=b)
        else:
            raise ValueError("assess_steering_readiness requires readout, v_pr, or v_enc")

    pos_list = list(readout.get("positive_words") or ())
    top1_gain = round(float(pos_list[0]["gain"]), 2) if pos_list else 0.0
    top3_slice = pos_list[:3]
    top3_mean_gain = round(sum(float(x["gain"]) for x in top3_slice) / len(top3_slice), 2) if top3_slice else 0.0

    ref_trans: float | None = None
    if v_enc is not None:
        enc_flat = v_enc.detach().to(device="cpu", dtype=torch.float32).flatten()
        enc_nrm = float(torch.linalg.vector_norm(enc_flat).item())
        if enc_nrm > 1e-12:
            ref_trans = round(float(torch.linalg.vector_norm(_select_j_ref(b, family) @ (enc_flat / enc_nrm)).item()), 4)

    is_unigram = bool(pos_words or is_unigram_synthesis)
    basis = "unigram_synthesis" if is_unigram else str(readout.get("space", "post_refiner"))
    basis_note = (
        "In-subspace M_union projection (unigram bag-of-words); do not compare top1_gain against 50-layer contextual Qwen3-VL post_refiner vectors."
        if is_unigram
        else "Contextual 50-layer Qwen3-VL + TokenRefiner extraction; grade primarily on split_half_cosine, mean_pairwise_cosine, and refiner_transmission."
    )

    echo_ratio: float | None = None
    off_target: list[str] = []
    if pos_words:
        req_clean = [w.strip().lower() for w in pos_words if w.strip()]
        expanded_stems: set[str] = set()
        for w in req_clean:
            expanded_stems.add(w[:4] if len(w) >= 4 else w)
            for fb in _SHORT_WORD_FALLBACKS.get(w, ()):
                expanded_stems.add(fb[:4] if len(fb) >= 4 else fb)
            if "-" in w:
                for part in w.split("-"):
                    if len(part) >= 3:
                        expanded_stems.add(part[:4] if len(part) >= 4 else part)
        w2i_rd = b["word_to_idxs"]
        m_c_rd = b["M_centered"]
        mu_pos_rd, pos_ids_rd, _, _ = _mean_word_direction(req_clean, w2i_rd, m_c_rd)
        per_word_vecs = [
            F.normalize(m_c_rd[c_ids].mean(dim=0), dim=0)
            for rw in req_clean
            for cand in (rw, *_SHORT_WORD_FALLBACKS.get(rw, ()))
            for c_ids in (_resolve_word_indices([cand], w2i_rd)[0],)
            if c_ids
        ]
        top_words = [str(item["word"]).lower() for item in pos_list[:8]]
        matched_top = 0
        for tw in top_words:
            if any(tw.startswith(st) or st.startswith(tw[:4]) for st in expanded_stems if st):
                matched_top += 1
                continue
            if pos_ids_rd:
                tw_ids, _, _ = _resolve_word_indices([tw], w2i_rd)
                if tw_ids:
                    mw_tw = F.normalize(m_c_rd[tw_ids].mean(dim=0), dim=0)
                    max_sim = max(
                        [float(torch.dot(mu_pos_rd, mw_tw).item())]
                        + [float(torch.dot(uw, mw_tw).item()) for uw in per_word_vecs]
                    )
                    if max_sim >= 0.18:
                        matched_top += 1
                        continue
            off_target.append(tw)
        echo_ratio = round(matched_top / max(len(top_words), 1), 2)

    check_tokens = set(w.lower() for w in pos_words) if pos_words else set(str(x["word"]).lower() for x in pos_list[:2])
    is_replacement = bool(check_tokens & _REPLACEMENT_CONCEPT_WORDS)
    rec_strength = "1.25 .. 1.55" if is_replacement else "1.00 .. 1.25"
    rt_str = f"{ref_trans:.3f}" if ref_trans is not None else "n/a"
    return {
        "basis": basis,
        "basis_note": basis_note,
        "top1_gain": top1_gain,
        "top3_mean_gain": top3_mean_gain,
        "refiner_transmission": ref_trans,
        "echo_ratio": echo_ratio,
        "off_target_words": off_target[:5],
        "is_replacement_concept": is_replacement,
        "recommended_mode": "add_norm_matched",
        "recommended_strength": rec_strength,
        "summary": f"basis={basis} top1=+{top1_gain:.2f} refiner_pass={rt_str}",
        "recommendations": [],
    }


def decode_vector(
    vec: torch.Tensor,
    *,
    v_enc: torch.Tensor | None = None,
    space: str = "post_refiner",
    family: str = "fl2va",
    scale: float = DEFAULT_STEER_SCALE,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    top_k: int = 8,
    holds: torch.Tensor | Sequence[torch.Tensor] | None = None,
    alpha: float = 1.0,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"vec must be a torch.Tensor, got {type(vec).__name__}")
    v_enc_flat: torch.Tensor | None = None
    if v_enc is not None:
        if not isinstance(v_enc, torch.Tensor):
            raise TypeError(f"v_enc must be a torch.Tensor, got {type(v_enc).__name__}")
        v_enc_flat = v_enc.detach().to(device="cpu", dtype=torch.float32).flatten()
        if v_enc_flat.numel() != ENCODER_DIM:
            raise ValueError(f"v_enc must have length {ENCODER_DIM}, got {v_enc_flat.numel()}")
    v_raw = vec.detach().to(device="cpu", dtype=torch.float32).flatten()
    if space == "auto":
        if v_raw.numel() == POST_REFINER_DIM:
            space = "post_refiner"
        elif v_raw.numel() == ENCODER_DIM:
            space = "encoder"
        else:
            raise ValueError(f"Cannot infer space from vector length {v_raw.numel()}; expected {POST_REFINER_DIM} or {ENCODER_DIM}")
    expected_dim = POST_REFINER_DIM if space == "post_refiner" else ENCODER_DIM if space == "encoder" else None
    if expected_dim is None:
        raise ValueError(f"space must be 'post_refiner', 'encoder', or 'auto', got {space!r}")
    if v_raw.numel() != expected_dim:
        raise ValueError(f"space={space!r} requires vector length {expected_dim}, got {v_raw.numel()}")

    norm_before = float(torch.linalg.vector_norm(v_raw.to(dtype=torch.float64)).item())
    v_eff = apply_soft_holds(v_raw, holds, alpha=alpha)
    norm_after = float(torch.linalg.vector_norm(v_eff.to(dtype=torch.float64)).item())
    if norm_after <= 1e-12:
        return {
            "space": space,
            "family": family,
            "norm_before_holds": norm_before,
            "norm_after_holds": norm_after,
            "alpha": float(alpha) if holds is not None else 0.0,
            "positive_words": [],
            "negative_words": [],
            "pos_summary": "",
            "neg_summary": "",
            "readiness": {
                "basis": space,
                "basis_note": "Zero vector norm.",
                "top1_gain": 0.0,
                "top3_mean_gain": 0.0,
                "refiner_transmission": 0.0,
                "echo_ratio": None,
                "off_target_words": [],
                "is_replacement_concept": False,
                "recommended_mode": "add_norm_matched",
                "recommended_strength": "1.00 .. 1.20",
                "summary": "zero vector norm",
                "recommendations": [],
            },
        }

    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    v_49 = (_select_j_wiener(b, family) @ v_eff) if space == "post_refiner" else v_eff
    d = F.normalize(v_49, dim=0) * float(scale)
    delta_z = b["M_union"] @ d
    z_base = b["cloze_base_union"]
    z_pos = z_base + delta_z.unsqueeze(0)
    z_neg = z_base - delta_z.unsqueeze(0)
    valid_pos = b["valid_pos_in_union"]
    lp_base = F.log_softmax(z_base, dim=-1)[:, valid_pos]
    lp_pos = F.log_softmax(z_pos, dim=-1)[:, valid_pos]
    lp_neg = F.log_softmax(z_neg, dim=-1)[:, valid_pos]
    pos_shift = torch.minimum(lp_pos - lp_base, lp_pos - lp_neg)
    neg_shift = torch.minimum(lp_neg - lp_base, lp_neg - lp_pos)
    neg_inf = torch.full_like(lp_pos, -1e9)
    pos_gain = torch.where(lp_pos > float(min_logprob), pos_shift, neg_inf).max(dim=0).values
    neg_gain = torch.where(lp_neg > float(min_logprob), neg_shift, neg_inf).max(dim=0).values
    words = b["words"]

    def _pick_unique(gains: torch.Tensor) -> list[dict[str, Any]]:
        k_search = min(max(int(top_k) * 5, 32), len(words))
        vals, idxs = torch.topk(gains, k=k_search)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for val, idx in zip(vals.tolist(), idxs.tolist()):
            if val <= -1e8:
                break
            w = words[idx]
            if w not in seen:
                seen.add(w)
                out.append({"word": w, "gain": round(float(val), 2)})
                if len(out) >= int(top_k):
                    break
        return out

    pos_list = _pick_unique(pos_gain)
    neg_list = _pick_unique(neg_gain)
    base_out: dict[str, Any] = {
        "space": space,
        "family": family,
        "norm_before_holds": round(norm_before, 4),
        "norm_after_holds": round(norm_after, 4),
        "alpha": float(alpha) if holds is not None else 0.0,
        "positive_words": pos_list,
        "negative_words": neg_list,
        "pos_summary": ", ".join(f"{item['word']} (+{item['gain']:.2f})" for item in pos_list),
        "neg_summary": ", ".join(f"{item['word']} (-{item['gain']:.2f})" for item in neg_list),
    }
    base_out["readiness"] = assess_steering_readiness(
        v_eff if space == "post_refiner" else None,
        v_enc=v_enc_flat if v_enc_flat is not None else (v_eff if space == "encoder" else None),
        readout=base_out,
        family=family,
        bundle=b,
    )
    return base_out


def _stem_matches_any(word: str, candidates: Sequence[str], *, allow_short_root_prefix: bool = True) -> bool:
    w = word.lower()
    for c in candidates:
        cl = c.lower()
        if w == cl or (len(w) >= 4 and len(cl) >= 4 and w.rstrip("s") == cl.rstrip("s")):
            return True
        if len(w) >= 5 and len(cl) >= 5 and (w.startswith(cl[:5]) or cl.startswith(w[:5])):
            return True
        if allow_short_root_prefix and ((len(cl) >= 4 and cl in w) or (len(w) >= 4 and w in cl)):
            if len(w) >= 4 and len(cl) >= 4 and (w.startswith(cl) or cl.startswith(w)):
                return True
        if (len(cl) >= 5 and cl in w) or (len(w) >= 5 and w in cl):
            return True
    return False


def check_b_side_alignment(
    readout: Mapping[str, Any],
    b_side: str,
    *,
    a_side: str = "",
    bundle: Mapping[str, Any] | None = None,
    erasure_readout: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    raw_a = re.findall(r"[a-z]{3,}", str(a_side or "").lower())
    raw_b = re.findall(r"[a-z]{3,}", str(b_side or "").lower())
    a_words = list(dict.fromkeys(t for t in raw_a if t not in _B_SIDE_STOPLIST))
    b_words = list(dict.fromkeys(t for t in raw_b if t not in _B_SIDE_STOPLIST))
    a_set = set(a_words)
    shared_ab = [bw for bw in b_words if _stem_matches_any(bw, a_words)]
    target_words = [bw for bw in b_words if bw not in a_set] or list(b_words)

    pos_words = [str(x["word"]).lower() for x in (readout.get("positive_words") or ())]
    pos_pool = list(pos_words)
    er_src = erasure_readout if erasure_readout is not None else readout.get("erasure_readout")
    if isinstance(er_src, Mapping):
        for x in (er_src.get("mu_d_positive_words") or ()):
            pw_er = str(x["word"]).lower()
            if pw_er not in pos_pool:
                pos_pool.append(pw_er)
    neg_words = [str(x["word"]).lower() for x in (readout.get("negative_words") or ())]

    matched_target = [tw for tw in target_words if _stem_matches_any(tw, pos_pool)]
    unmatched_target = [tw for tw in target_words if tw not in matched_target]
    inverted_target = [
        tw for tw in target_words
        if _stem_matches_any(tw, neg_words, allow_short_root_prefix=False) and tw not in matched_target
    ]
    subtracted_a = [aw for aw in a_words if _stem_matches_any(aw, neg_words) and not _stem_matches_any(aw, pos_pool)]
    coverage = round(len(matched_target) / len(target_words), 3) if target_words else 1.0
    effective_denom = min(len(target_words), max(8, len(pos_words))) if target_words else 1
    effective_coverage = round(len(matched_target) / effective_denom, 3) if target_words else 1.0

    max_sem_cos: float | None = None
    if unmatched_target and pos_pool and effective_coverage < 0.25:
        try:
            b = dict(bundle) if bundle is not None else (load_j_lens_bundle() if bundle_available() else {})
            w2i, m_c = b.get("word_to_idxs"), b.get("M_centered")
            if w2i is not None and m_c is not None:
                t_vecs: list[torch.Tensor] = []
                for tw in unmatched_target:
                    for cand in (tw, tw.rstrip("s"), *_SHORT_WORD_FALLBACKS.get(tw, ())):
                        ids, _, _ = _resolve_word_indices([cand], w2i)
                        if ids:
                            t_vecs.append(F.normalize(m_c[ids].mean(dim=0), dim=0))
                            break
                p_vecs = [
                    F.normalize(m_c[ids].mean(dim=0), dim=0)
                    for pw in pos_pool[:16]
                    for ids in (_resolve_word_indices([pw], w2i)[0],)
                    if ids
                ]
                if t_vecs and p_vecs:
                    max_sem_cos = round(max(float(torch.dot(tv, pv).item()) for tv in t_vecs for pv in p_vecs), 3)
        except Exception:
            max_sem_cos = None

    warnings: list[str] = []
    if target_words and not matched_target and (max_sem_cos is None or max_sem_cos < 0.25):
        warnings.append(f"0/{len(target_words)} b_side target words ({target_words[:6]}) appear in J-Lens (+) readout {pos_words[:6]}.")
    elif len(target_words) >= 4 and effective_coverage < 0.25 and (shared_ab or subtracted_a) and (max_sem_cos is None or max_sem_cos < 0.35):
        warnings.append(f"only {len(matched_target)}/{len(target_words)} b_side target words ({matched_target}) survived into J-Lens (+) readout {pos_words[:6]}.")
    if inverted_target:
        warnings.append(f"b_side word(s) {inverted_target} appear in J-Lens (-) negative readout {neg_words[:6]}.")
    return {
        "target_words": target_words,
        "matched_pos": matched_target,
        "inverted_neg": inverted_target,
        "shared_pole_words": shared_ab,
        "subtracted_a_words": subtracted_a,
        "coverage": coverage,
        "effective_coverage": effective_coverage,
        "max_semantic_cosine": max_sem_cos,
        "warnings": warnings,
        "warning": " ".join(warnings),
    }


def _control_vector_search_roots() -> list[Path]:
    """Return deduplicated `control_vectors` roots from `midlayer`, `folder_paths`, `H3_MODEL_STORE`, and `COMFY_ROOT`."""
    cands: list[Path] = []
    try:
        from . import midlayer as _ml

        cands.extend(_ml._control_vectors_roots())
    except Exception:
        pass
    fp_mod = sys.modules.get("folder_paths")
    if fp_mod is not None:
        try:
            for p in fp_mod.get_folder_paths("control_vectors") or ():
                cands.append(Path(p))
        except Exception:
            pass
        models_root = getattr(fp_mod, "models_dir", None)
        if models_root:
            cands.append(Path(models_root) / "control_vectors")
    try:
        from workflows import h3_env

        h3_env.load()
    except Exception:
        pass
    store_env = os.environ.get("H3_MODEL_STORE", "").strip()
    if store_env:
        cands.append(Path(store_env) / "control_vectors")
    cands.append(COMFY_ROOT / "models" / "control_vectors")

    out: list[Path] = []
    seen: set[Path] = set()
    for c in cands:
        try:
            rp = c.resolve()
        except OSError:
            rp = c
        if rp not in seen:
            seen.add(rp)
            out.append(c)
    return out


def _resolve_vector_path(source: str | os.PathLike, family: str = "fl2va") -> Path:
    path = Path(source)
    if path.is_file():
        return path
    try:
        from . import midlayer as _ml

        return _ml.resolve_midlayer_vector_path(source)
    except Exception:
        pass
    roots = _control_vector_search_roots()
    for cv_dir in roots:
        for cand in (cv_dir / path, cv_dir / f"{path.name}.safetensors"):
            if cand.is_file():
                return cand
    stem = path.stem.split("__")[0]
    fam = _canonical_synth_family(family)
    for cv_dir in roots:
        if not cv_dir.is_dir():
            continue
        for pat in (
            f"{stem}__qwen3vl_*.safetensors",
            f"{stem}__{fam}__diff_span__*.safetensors",
            f"{stem}__{fam}__*.safetensors",
            f"{stem}__*.safetensors",
        ):
            hits = sorted(cv_dir.rglob(pat))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Control vector file not found: {source}")


def _extract_midlayer_enc_vector(sf: Any, f_keys: set[str]) -> torch.Tensor:
    if "mu50" in f_keys:
        return sf.get_tensor("mu50").to(dtype=torch.float32).flatten()
    u_hat = sf.get_tensor("u_hat").to(dtype=torch.float32)
    if "raw_norm" in f_keys:
        raw_nrm = sf.get_tensor("raw_norm").to(dtype=torch.float32).unsqueeze(-1)
        return (u_hat * raw_nrm).mean(dim=0).flatten()
    return u_hat.mean(dim=0).flatten()


def _load_vector_from_source(
    source: str | os.PathLike | torch.Tensor,
    space: str = "post_refiner",
    *,
    preferred_family: str = "fl2va",
) -> tuple[torch.Tensor, str, dict[str, Any]]:
    if isinstance(source, torch.Tensor):
        return source.detach().to(device="cpu", dtype=torch.float32).flatten(), "tensor", {}
    path = _resolve_vector_path(source, family=preferred_family)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        meta: dict[str, Any] = {}
        for k, val in raw_meta.items():
            try:
                meta[k] = json.loads(val)
            except Exception:
                meta[k] = val
        f_keys = set(f.keys())
        key = f"vector.{space}"
        if key in f_keys:
            tensor = f.get_tensor(key).to(dtype=torch.float32).flatten()
        elif space == "encoder" and (
            "h3_midlayer_json" in raw_meta or "mu50" in f_keys or "u_hat" in f_keys
        ):
            tensor = _extract_midlayer_enc_vector(f, f_keys)
            if isinstance(meta.get("h3_midlayer_json"), Mapping):
                meta = dict(meta["h3_midlayer_json"])
        else:
            raise KeyError(f"{path.name} does not contain tensor {key!r} (available: {list(f.keys())})")
    return tensor, path.name, meta


def decode_erasure_payload(
    v_pr: torch.Tensor,
    erasure_vr: torch.Tensor,
    erasure_diag: torch.Tensor,
    *,
    erasure_mu_d: torch.Tensor | None = None,
    v1d_readout: Mapping[str, Any] | None = None,
    family: str = "fl2va",
    scale: float = DEFAULT_STEER_SCALE,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    top_k: int = 8,
    max_axes: int = 4,
    holds: Sequence[torch.Tensor] | None = None,
    alpha: float = 1.0,
    erasure_spectrum: Mapping[str, Any] | None = None,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    v_base = apply_soft_holds(v_pr, holds, alpha=alpha) if holds else v_pr.detach().to(device="cpu", dtype=torch.float32).flatten()
    vr_cpu = erasure_vr.detach().to(device="cpu", dtype=torch.float32)
    diag_cpu = erasure_diag.detach().to(device="cpu", dtype=torch.float32).flatten()
    rank = int(vr_cpu.shape[0]) if vr_cpu.ndim == 2 else 0

    mu_d_eff = v_base
    cos_mu_v1d = 1.0
    mu_d_ro: dict[str, Any] | None = None
    rescued_words: list[str] = []
    if erasure_mu_d is not None:
        mu_raw = erasure_mu_d.detach().to(device="cpu", dtype=torch.float32).flatten()
        if float(torch.linalg.vector_norm(mu_raw).item()) > 1e-12 and float(torch.linalg.vector_norm(v_pr).item()) > 1e-12:
            cos_mu_v1d = round(
                float(F.cosine_similarity(mu_raw.unsqueeze(0), v_pr.detach().cpu().float().flatten().unsqueeze(0)).item()), 4
            )
        mu_d_eff = apply_soft_holds(mu_raw, holds, alpha=alpha) if holds else mu_raw
        mu_d_ro = decode_vector(mu_d_eff, space="post_refiner", family=family, scale=scale, min_logprob=min_logprob, top_k=top_k, bundle=b)
        v1d_ro = v1d_readout or decode_vector(v_base, space="post_refiner", family=family, scale=scale, min_logprob=min_logprob, top_k=top_k, bundle=b)
        v1d_pos_set = {str(x["word"]).lower() for x in (v1d_ro.get("positive_words") or ())}
        rescued_words = [str(x["word"]) for x in (mu_d_ro.get("positive_words") or ()) if str(x["word"]).lower() not in v1d_pos_set]

    ref_push = mu_d_eff.to(dtype=torch.float64)
    axes_out: list[dict[str, Any]] = []
    erased_words: list[str] = []
    seen_erased: set[str] = set()
    _erased_filler = {
        "possibly", "likely", "elsewhere", "similarly", "perhaps", "stuff", "notably", "maybe",
        "consistently", "unlike", "particular", "akin", "further", "surprisingly", "unfortunately", "admittedly", "potentially",
    }
    for k in range(min(int(max_axes), rank)):
        vk = vr_cpu[k].flatten()
        if holds and float(alpha) > 0.0:
            vk = apply_soft_holds(vk, holds, alpha=min(float(alpha), 1.0))
        if float(torch.linalg.vector_norm(vk).item()) <= 1e-9:
            continue
        if float(torch.dot(vk.to(dtype=torch.float64), -ref_push).item()) < 0.0:
            vk = -vk
        ro_k = decode_vector(vk, space="post_refiner", family=family, scale=scale, min_logprob=min_logprob, top_k=min(int(top_k), 6), bundle=b)
        d_val = round(float(diag_cpu[k].item()), 3) if k < diag_cpu.numel() else 0.0
        pos_k = list(ro_k.get("positive_words") or ())
        picked_k = 0
        for item in pos_k:
            w_s = str(item["word"])
            wl = w_s.lower()
            if wl not in seen_erased and wl not in _PROMPT_RECEPTOR_STOPWORDS and wl not in _erased_filler:
                seen_erased.add(wl)
                erased_words.append(w_s)
                picked_k += 1
                if picked_k >= 3:
                    break
        axes_out.append(
            {
                "axis": k,
                "diag": d_val,
                "erases_words": pos_k,
                "opposing_words": list(ro_k.get("negative_words") or ()),
                "erases_summary": ro_k.get("pos_summary", ""),
                "opposing_summary": ro_k.get("neg_summary", ""),
            }
        )
    out_er: dict[str, Any] = {
        "rank": rank,
        "diag": [round(float(x), 3) for x in diag_cpu[:rank].tolist()],
        "cos_mu_d_v1d": cos_mu_v1d,
        "mu_d_pos_summary": mu_d_ro.get("pos_summary", "") if mu_d_ro else "",
        "mu_d_positive_words": list(mu_d_ro.get("positive_words") or ()) if mu_d_ro else [],
        "rescued_words": rescued_words,
        "erased_pole_a_words": erased_words[:10],
        "erased_summary": ", ".join(erased_words[:8]),
        "vr_axes": axes_out,
    }
    if erasure_spectrum:
        out_er["spectrum"] = dict(erasure_spectrum)
    return out_er


def _load_prompt_text_or_file(prompt: str | os.PathLike) -> str:
    if isinstance(prompt, Path):
        return prompt.read_text(encoding="utf-8") if prompt.is_file() else str(prompt)
    raw = str(prompt).strip()
    if not raw or "\n" in raw or len(raw) > 240:
        return raw
    for cand in (Path(raw), REPO_ROOT / raw, REPO_ROOT / "prompt_bank" / raw, REPO_ROOT / "prompt_bank" / f"{raw}.txt"):
        try:
            if cand.is_file():
                return cand.read_text(encoding="utf-8")
        except OSError:
            pass
    return raw


def extract_prompt_subject_words(prompt: str | os.PathLike) -> list[str]:
    txt = _load_prompt_text_or_file(prompt)
    if not txt:
        return []
    words: list[str] = []

    def _add(w: str) -> None:
        wl = w.lower().strip("-")
        if len(wl) >= 3 and wl not in _SUBJECT_STOPWORDS and wl not in words:
            words.append(wl)

    txt_l = txt.lower()
    for mk in _MEDIUM_KEYWORDS:
        if re.search(r"\b" + re.escape(mk) + r"\b", txt_l):
            _add(mk)
            break
    m_shot = re.search(r"\[Shot\s*\d+\]\s*([A-Za-z0-9-]+)", txt)
    if m_shot:
        _add(m_shot.group(1))

    m_sub1 = re.search(r"<Subject\s*1>\s+is\s+([^.\n]+)", txt, flags=re.IGNORECASE)
    if m_sub1:
        sub1_clean = re.sub(r"<(?:Picture|Video|Subject)\s*\d+>", " ", m_sub1.group(1))
        head_np = _NP_MODIFIER_RE.split(sub1_clean, maxsplit=1)[0].split(",")[0]
        for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", head_np):
            _add(w)

    desc = txt
    for hdr in ("integrated_multimodal_description:", "detailed_description:"):
        if hdr in desc:
            desc = desc.split(hdr, 1)[1]
            break
    desc = re.split(r"\n\s*(?:overall_soundscape|non_diegetic_music|audio_description):", desc)[0]
    desc_no_tags = re.sub(r"<(?:Picture|Video|Subject)\s*\d+>", " ", desc)
    desc_no_tags = re.sub(r"<\|caption_start\|>.*?<\|caption_end\|>", " ", desc_no_tags, flags=re.S)

    actor_words_before = len(words)
    if not m_sub1:
        for s in re.split(r"(?<=[.!?;])\s+", desc_no_tags):
            pre_d = s.split("<d>")[0]
            m_act = re.search(
                r"^(.+?)(?:\b(?:on-screen|off-screen|produces\s+no\s+vocal\s+sound)\b|\(S\d+\))",
                pre_d,
                flags=re.IGNORECASE,
            )
            if m_act:
                clause_clean = re.sub(r"\[Shot\s*\d+\]", " ", m_act.group(1)).strip()
                m_tail_actor = re.search(r",\s*and\s+((?:the|a|an)\s+[a-zA-Z0-9\s-]+)$", clause_clean, flags=re.IGNORECASE)
                if m_tail_actor:
                    clause_clean = m_tail_actor.group(1).strip()
                clause_clean = re.sub(
                    r"^(?:the\s+shot|the\s+camera|a\s+(?:wide|close|medium|tight|low|high)\s+shot)[^,]*,\s*",
                    "",
                    clause_clean,
                    flags=re.IGNORECASE,
                ).strip()
                if re.match(r"^(?:as|when|while|from|in|at|on|inside|outside|behind|across|beneath|under)\b", clause_clean, flags=re.IGNORECASE) and "," in clause_clean:
                    clause_clean = clause_clean.split(",", 1)[1].strip()
                first_clause = re.split(r"['\u2019]s\b", clause_clean.split(",")[0].strip(), maxsplit=1)[0].strip()
                if re.match(r"^(?:his|her|their|its|she|he|they|the\s+shot|the\s+camera|a\s+(?:wide|close|medium|tight|low|high)\s+shot|from\b|through\b)\b", first_clause, flags=re.IGNORECASE):
                    continue
                for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", _NP_MODIFIER_RE.split(first_clause, maxsplit=1)[0]):
                    _add(w)

    if len(words) == actor_words_before and not m_sub1:
        for s in re.split(r"(?<=[.!?;])\s+", desc_no_tags)[:2]:
            if re.search(r"\b(?:aligns?|referenced|exact\s+framing|no\s+people\s+are\s+present)\b", s, flags=re.IGNORECASE):
                continue
            s_clean = re.sub(r"\[Shot\s*\d+\]", " ", s).strip()
            if re.match(r"^(?:the\s+camera|she|he|they|his|her|their)\b", s_clean, flags=re.IGNORECASE):
                continue
            s_clean = re.sub(r"^.*?\bshot\s+frames\s+", "", s_clean, flags=re.IGNORECASE)
            s_clean = re.split(r"['\u2019]s\b", re.sub(r"\b\d+(?:\.\d+)?-second\b", " ", s_clean), maxsplit=1)[0]
            for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", _NP_MODIFIER_RE.split(s_clean, maxsplit=1)[0]):
                _add(w)
                if len(words) >= 6:
                    break
            if len(words) >= 5:
                break
    return words[:8]


def analyze_prompt_coupling(
    v_pr: torch.Tensor | None = None,
    prompt: str | os.PathLike = "",
    *,
    pos_words: Sequence[str] | None = None,
    readout: Mapping[str, Any] | None = None,
    family: str = "fl2va",
    already_contrasted: bool = False,
    erasure_vr: torch.Tensor | None = None,
    erasure_diag: torch.Tensor | None = None,
    top_k: int = 6,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Advisory CPU Token-Wise Prompt Receptor Scan for `sculpt.py` & UI heatmap."""
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    w2i, m_centered = b["word_to_idxs"], b["M_centered"]
    txt = _load_prompt_text_or_file(prompt)
    if not txt.strip():
        return {
            "subject_words": [], "top_receptors": [], "subject_receptors": [], "token_heatmap": [],
            "max_receptor_cos": 0.0, "mean_subject_cos": 0.0, "summary": "no prompt provided", "recommendations": [],
        }

    seed_words = list(pos_words) if pos_words else []
    if not seed_words:
        if readout is None and v_pr is not None:
            readout = decode_vector(v_pr, space="post_refiner", family=family, bundle=b)
        if readout is not None:
            seed_words = [str(x["word"]) for x in list(readout.get("positive_words") or ())[:4]]

    mu_steer, steer_ids, _, _ = _mean_word_direction(seed_words, w2i, m_centered)
    if not steer_ids:
        return {
            "subject_words": extract_prompt_subject_words(txt), "top_receptors": [], "subject_receptors": [],
            "token_heatmap": [], "max_receptor_cos": 0.0, "mean_subject_cos": 0.0, "summary": "no matched steer words",
            "recommendations": [],
        }

    desc = txt
    for hdr in ("integrated_multimodal_description:", "detailed_description:"):
        if hdr in desc:
            desc = desc.split(hdr, 1)[1]
            break
    desc = re.split(r"\n\s*(?:overall_soundscape|non_diegetic_music|audio_description):", desc)[0]
    desc = re.sub(r"\[Shot\s*\d+\]|<(?:Picture|Video|Subject)\s*\d+>", " ", re.sub(r"<d>.*?</d>", " ", desc, flags=re.S))

    uniq_words = list(dict.fromkeys(w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", desc.lower()) if w not in _PROMPT_RECEPTOR_STOPWORDS))
    scored: list[dict[str, Any]] = []
    word_cos_map: dict[str, float] = {}
    matched_uwords: list[str] = []
    matched_mvecs: list[torch.Tensor] = []
    for w in uniq_words:
        w_ids, _, _ = _resolve_word_indices([w], w2i)
        if w_ids:
            mw = F.normalize(m_centered[w_ids].mean(dim=0), dim=0)
            c_val = round(float(torch.dot(mu_steer, mw).item()), 3)
            word_cos_map[w] = c_val
            matched_uwords.append(w)
            matched_mvecs.append(mw)
            scored.append({"word": w, "cosine": c_val})
    scored.sort(key=lambda item: float(item["cosine"]), reverse=True)
    top_receptors = scored[:top_k]

    top_erased_words: list[dict[str, Any]] = []
    word_erase_map: dict[str, float] = {}
    if erasure_vr is not None and erasure_diag is not None and len(matched_mvecs) >= 2:
        j_ref_pc = _select_j_ref(b, family)
        w_pr_mat = F.normalize((torch.stack(matched_mvecs, dim=0) @ b["Sigma_49_p030"].T) @ j_ref_pc.T, dim=-1).to(dtype=torch.float64)
        w_pr_c = w_pr_mat - w_pr_mat.mean(dim=0, keepdim=True)
        vr64 = erasure_vr.detach().to(device="cpu", dtype=torch.float64)
        d64 = erasure_diag.detach().to(device="cpu", dtype=torch.float64).flatten().clamp(0.0, 1.0)
        r_eff = min(int(vr64.shape[0]), int(d64.numel()))
        if r_eff >= 1:
            e_mat = ((w_pr_c @ vr64[:r_eff].T) * d64[:r_eff].unsqueeze(0)) @ vr64[:r_eff]
            e_nrms = torch.linalg.vector_norm(e_mat, dim=-1)
            ratios = (e_nrms / torch.linalg.vector_norm(w_pr_c, dim=-1).clamp(min=1e-9)).tolist()
            erased_scored = []
            for w_k, rat_k, en_k in zip(matched_uwords, ratios, e_nrms.tolist()):
                r_round = round(float(rat_k), 3)
                word_erase_map[w_k] = r_round
                erased_scored.append({"word": w_k, "erasure_ratio": r_round, "erasure_norm": round(float(en_k), 3)})
            erased_scored.sort(key=lambda item: float(item["erasure_ratio"]), reverse=True)
            top_erased_words = erased_scored[:top_k]

    subj_words = extract_prompt_subject_words(txt)
    subj_receptors: list[dict[str, Any]] = []
    for sw in subj_words:
        if sw == "live-action":
            continue
        if sw not in word_cos_map:
            sw_ids, _, _ = _resolve_word_indices([sw], w2i)
            if sw_ids:
                word_cos_map[sw] = round(float(torch.dot(mu_steer, F.normalize(m_centered[sw_ids].mean(dim=0), dim=0)).item()), 3)
        if sw in word_cos_map:
            subj_receptors.append({"word": sw, "cosine": word_cos_map[sw]})

    subj_set = {sw.lower() for sw in subj_words if sw != "live-action"}
    top_rec_set = {str(x["word"]).lower() for x in top_receptors}
    token_heatmap: list[dict[str, Any]] = []
    for raw_tok in re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", desc):
        w_low = raw_tok.lower()
        if len(w_low) < 3 or w_low in _PROMPT_RECEPTOR_STOPWORDS:
            token_heatmap.append({"word": raw_tok, "cosine": 0.0, "role": "stopword"})
            continue
        c_tok = float(word_cos_map.get(w_low, 0.0))
        role = "subject" if w_low in subj_set else ("receptor" if (w_low in top_rec_set and c_tok >= 0.12) else "neutral")
        token_heatmap.append({"word": raw_tok, "cosine": c_tok, "erasure_ratio": float(word_erase_map.get(w_low, 0.0)), "role": role})

    max_rec_cos = float(top_receptors[0]["cosine"]) if top_receptors else 0.0
    mean_subj_cos = round(sum(float(x["cosine"]) for x in subj_receptors) / len(subj_receptors), 3) if subj_receptors else 0.0
    rec_str = ", ".join(f"{x['word']} ({x['cosine']:+.2f})" for x in top_receptors[:4])
    sub_str = ", ".join(f"{x['word']} ({x['cosine']:+.2f})" for x in subj_receptors[:4])
    return {
        "subject_words": subj_words,
        "top_receptors": top_receptors,
        "top_erased_words": top_erased_words,
        "subject_receptors": subj_receptors,
        "token_heatmap": token_heatmap,
        "max_receptor_cos": max_rec_cos,
        "mean_subject_cos": mean_subj_cos,
        "summary": f"receptors=[{rec_str}] subject=[{sub_str or 'none'}]",
        "recommendations": [],
    }


def decode_safetensors(
    path: str | os.PathLike,
    *,
    scale: float = DEFAULT_STEER_SCALE,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    top_k: int = 8,
    holds: Sequence[str | os.PathLike | torch.Tensor] | None = None,
    hold_words: str | Sequence[str] | None = None,
    alpha: float = 1.0,
    prompt: str | os.PathLike | None = None,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_path = _resolve_vector_path(path)
    with safe_open(str(resolved_path), framework="pt", device="cpu") as f_peek:
        peek_meta = f_peek.metadata() or {}
        if "h3_midlayer_json" in peek_meta and "vector.post_refiner" not in set(f_peek.keys()):
            ml_meta = json.loads(peek_meta["h3_midlayer_json"])
            f_keys = set(f_peek.keys())
            b = dict(bundle) if bundle is not None else load_j_lens_bundle()
            mu50 = _extract_midlayer_enc_vector(f_peek, f_keys)
            hold_tensors_enc: list[torch.Tensor] = []
            hold_names: list[str] = []
            if holds:
                for h_src in holds:
                    if isinstance(h_src, torch.Tensor):
                        ht = h_src.detach().to(device="cpu", dtype=torch.float32).flatten()
                        if ht.numel() == POST_REFINER_DIM:
                            ht = (_select_j_wiener(b, "fl2va").to(dtype=torch.float32) @ ht).flatten()
                        hold_tensors_enc.append(ht)
                        hold_names.append("tensor")
                    else:
                        try:
                            ht_enc, hname, _ = _load_vector_from_source(
                                h_src, space="encoder", preferred_family="fl2va"
                            )
                            hold_tensors_enc.append(ht_enc)
                            hold_names.append(hname)
                        except KeyError:
                            ht_pr, hname, hmeta = _load_vector_from_source(
                                h_src, space="post_refiner", preferred_family="fl2va"
                            )
                            hfam = str(hmeta.get("family", "fl2va")).strip() or "fl2va"
                            ht_enc = (_select_j_wiener(b, hfam).to(dtype=torch.float32) @ ht_pr).flatten()
                            hold_tensors_enc.append(ht_enc)
                            hold_names.append(hname)
            hw_list = _parse_word_list(hold_words)
            if hw_list:
                hw_synth = synthesize_from_words(hw_list, family="fl2va", bundle=b)
                hold_tensors_enc.append(hw_synth["vector.encoder"])
                hold_names.append(f"words:{','.join(hw_list)}")
            enc_readout = decode_vector(
                mu50,
                space="encoder",
                family="fl2va",
                scale=scale,
                min_logprob=min_logprob,
                top_k=top_k,
                holds=hold_tensors_enc or None,
                alpha=alpha,
                bundle=b,
            )
            mu50_eff = apply_soft_holds(mu50, hold_tensors_enc, alpha=alpha) if hold_tensors_enc else mu50
            ref_push64 = mu50_eff.to(dtype=torch.float64)
            metrics = ml_meta.get("metrics") if isinstance(ml_meta.get("metrics"), Mapping) else {}
            rt_meta = ml_meta.get("routing") if isinstance(ml_meta.get("routing"), Mapping) else {}
            lw_stats: dict[str, Any] | None = None
            if "layer_weight" in f_keys:
                lw_t = f_peek.get_tensor("layer_weight").to(dtype=torch.float32).flatten()
                if lw_t.numel() > 0:
                    lw_stats = {
                        "min": round(float(lw_t.min().item()), 4),
                        "mean": round(float(lw_t.mean().item()), 4),
                        "max": round(float(lw_t.max().item()), 4),
                        "values": [round(float(x), 4) for x in lw_t.tolist()],
                    }
            lpc_stats: dict[str, Any] | None = None
            if "layer_pair_cos" in f_keys:
                lpc_t = f_peek.get_tensor("layer_pair_cos").to(dtype=torch.float32).flatten()
                if lpc_t.numel() > 0:
                    lpc_stats = {
                        "min": round(float(lpc_t.min().item()), 4),
                        "mean": round(float(lpc_t.mean().item()), 4),
                        "max": round(float(lpc_t.max().item()), 4),
                        "values": [round(float(x), 4) for x in lpc_t.tolist()],
                    }
            er_layers = (
                [int(x) for x in f_peek.get_tensor("erasure_layers").flatten().tolist()]
                if "erasure_layers" in f_keys
                else [int(x) for x in (metrics.get("erasure_anchor_layers") or ())]
            )
            rank = int(metrics.get("erasure_rank") or (len(er_layers) and "erasure_vr" in f_keys and int(f_peek.get_tensor("erasure_vr").shape[1]) or 0))
            er_rep: dict[str, Any] | None = None
            if rank > 0 or er_layers:
                diag_vals = (
                    [round(float(x), 3) for x in f_peek.get_tensor("erasure_diag").flatten().tolist()[:8]]
                    if "erasure_diag" in f_keys
                    else []
                )
                vr_axes: list[dict[str, Any]] = []
                if "erasure_vr" in f_keys and "erasure_diag" in f_keys:
                    vr_all = f_peek.get_tensor("erasure_vr").to(dtype=torch.float32)
                    dg_all = f_peek.get_tensor("erasure_diag").to(dtype=torch.float32)
                    if vr_all.ndim == 3 and vr_all.shape[0] > 0:
                        mid_anchor_idx = vr_all.shape[0] // 2
                        anchor_l = er_layers[mid_anchor_idx] if mid_anchor_idx < len(er_layers) else None
                        for r_i in range(min(4, int(vr_all.shape[1]))):
                            d_val = float(dg_all[mid_anchor_idx, r_i].item())
                            if d_val <= 1e-6:
                                continue
                            vk = vr_all[mid_anchor_idx, r_i].flatten()
                            if hold_tensors_enc and float(alpha) > 0.0:
                                vk = apply_soft_holds(vk, hold_tensors_enc, alpha=min(float(alpha), 1.0))
                            if float(torch.linalg.vector_norm(vk).item()) <= 1e-9:
                                continue
                            if float(torch.dot(vk.to(dtype=torch.float64), -ref_push64).item()) < 0.0:
                                vk = -vk
                            ax_rep = decode_vector(
                                vk,
                                space="encoder",
                                family="fl2va",
                                scale=scale,
                                min_logprob=min_logprob,
                                top_k=min(5, int(top_k)),
                                bundle=b,
                            )
                            vr_axes.append(
                                {
                                    "axis": r_i,
                                    "layer": anchor_l,
                                    "diag": round(d_val, 3),
                                    "summary": str(ax_rep.get("pos_summary") or ""),
                                }
                            )
                er_rep = {
                    "rank": rank,
                    "cos_mu_d_v1d": 1.0,
                    "anchor_layers": er_layers,
                    "diag": diag_vals,
                    "erased_summary": (
                        f"{len(er_layers)}-anchor L{min(ml_meta.get('layers') or [15])}-{max(ml_meta.get('layers') or [36])} "
                        f"Pole-A erasure (layers {er_layers}, mean diag {metrics.get('erasure_mean_diag')})"
                    ),
                    "mu_d_pos_summary": str(enc_readout.get("pos_summary") or ""),
                    "rescued_words": [],
                    "vr_axes": vr_axes,
                }
            rd = dict(enc_readout.get("readiness") or {})
            rd["summary"] = (
                f"L{min(ml_meta.get('layers') or [15])}-{max(ml_meta.get('layers') or [36])} v3 · "
                f"peak L{metrics.get('snr_peak_layer')} · PairCos {metrics.get('mean_pair_cos_mid')} · Erasure r={rank}"
            )
            enc_readout["readiness"] = rd
            if er_rep is not None:
                enc_readout["erasure_readout"] = er_rep
            if prompt is not None and str(prompt).strip():
                enc_readout["prompt_coupling"] = analyze_prompt_coupling(
                    None,
                    prompt,
                    readout=enc_readout,
                    family="fl2va",
                    erasure_vr=None,
                    erasure_diag=None,
                    bundle=b,
                )
            return {
                "file": resolved_path.name,
                "name": str(ml_meta.get("name") or resolved_path.stem),
                "format": str(ml_meta.get("format") or ""),
                "family": rt_meta.get("families") or ["video"],
                "layers": list(ml_meta.get("layers") or []),
                "routing": dict(rt_meta),
                "metrics": dict(metrics),
                **({"layer_weight": lw_stats} if lw_stats is not None else {}),
                **({"layer_pair_cos": lpc_stats} if lpc_stats is not None else {}),
                **({"erasure_layers": er_layers} if er_layers else {}),
                "holds": hold_names,
                "alpha": float(alpha) if hold_tensors_enc else 0.0,
                "post_refiner": enc_readout,
                "encoder": enc_readout,
                **({"erasure_readout": er_rep} if er_rep is not None else {}),
            }

    v_pr, name, meta = _load_vector_from_source(resolved_path, space="post_refiner")
    family = str(meta.get("family", "fl2va"))
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()

    hold_tensors_pr: list[torch.Tensor] = []
    hold_tensors_enc: list[torch.Tensor] = []
    hold_names: list[str] = []
    if holds:
        for h_src in holds:
            ht, hname, _ = _load_vector_from_source(h_src, space="post_refiner")
            hold_tensors_pr.append(ht)
            hold_names.append(hname)
            try:
                ht_enc, _, _ = _load_vector_from_source(h_src, space="encoder")
                hold_tensors_enc.append(ht_enc)
            except Exception:
                pass
    hw_list = _parse_word_list(hold_words)
    if hw_list:
        hw_synth = synthesize_from_words(hw_list, family=_canonical_synth_family(family), bundle=b)
        hold_tensors_pr.append(hw_synth["vector.post_refiner"])
        hold_tensors_enc.append(hw_synth["vector.encoder"])
        hold_names.append(f"words:{','.join(hw_list)}")

    pr_readout = decode_vector(
        v_pr, space="post_refiner", family=family, scale=scale, min_logprob=min_logprob,
        top_k=top_k, holds=hold_tensors_pr or None, alpha=alpha, bundle=b,
    )
    out: dict[str, Any] = {
        "file": name, "name": meta.get("name", Path(name).stem), "family": family,
        "holds": hold_names, "alpha": float(alpha) if hold_tensors_pr else 0.0, "post_refiner": pr_readout,
    }

    v_enc_eff: torch.Tensor | None = None
    erasure_vr_t: torch.Tensor | None = None
    erasure_diag_t: torch.Tensor | None = None
    erasure_mud_t: torch.Tensor | None = None
    with safe_open(str(resolved_path), framework="pt", device="cpu") as f:
        f_keys = set(f.keys())
        if "erasure.vr" in f_keys and "erasure.diag" in f_keys:
            erasure_vr_t = f.get_tensor("erasure.vr").to(dtype=torch.float32)
            erasure_diag_t = f.get_tensor("erasure.diag").to(dtype=torch.float32)
            if "erasure.mu_d" in f_keys:
                erasure_mud_t = f.get_tensor("erasure.mu_d").to(dtype=torch.float32)
        if "vector.encoder" in f_keys:
            v_enc = f.get_tensor("vector.encoder").to(dtype=torch.float32).flatten()
            v_enc_eff = apply_soft_holds(v_enc, hold_tensors_enc, alpha=alpha) if hold_tensors_enc else v_enc
            out["encoder"] = decode_vector(v_enc_eff, space="encoder", family=family, scale=scale, min_logprob=min_logprob, top_k=top_k, bundle=b)
            j_ref, j_w, j_63 = _select_j_ref(b, family), _select_j_wiener(b, family), b["J_49_to_63"]
            out["refiner_forward_cosine"] = round(float(F.cosine_similarity((j_ref @ v_enc).unsqueeze(0), v_pr.unsqueeze(0)).item()), 4)
            out["wiener_j63_cosine"] = round(float(F.cosine_similarity((j_63 @ (j_w @ v_pr)).unsqueeze(0), (j_63 @ v_enc).unsqueeze(0)).item()), 4)

    if erasure_vr_t is not None and erasure_diag_t is not None:
        qrep_meta = meta.get("quality_report") if isinstance(meta.get("quality_report"), Mapping) else {}
        spec_meta = qrep_meta.get("erasure_spectrum") if isinstance(qrep_meta, Mapping) else None
        er_rep = decode_erasure_payload(
            v_pr, erasure_vr_t, erasure_diag_t, erasure_mu_d=erasure_mud_t, v1d_readout=pr_readout,
            family=family, scale=scale, min_logprob=min_logprob, top_k=top_k,
            holds=hold_tensors_pr or None, alpha=alpha,
            erasure_spectrum=spec_meta if isinstance(spec_meta, Mapping) else None, bundle=b,
        )
        out["erasure_readout"] = er_rep
        pr_readout["erasure_readout"] = er_rep

    v_pr_eff = apply_soft_holds(v_pr, hold_tensors_pr, alpha=alpha) if hold_tensors_pr else v_pr
    pairs_meta_rd = meta.get("pairs") if isinstance(meta.get("pairs"), Mapping) else {}
    prov_meta_rd = meta.get("provenance") if isinstance(meta.get("provenance"), Mapping) else {}
    is_unigram_file = bool(
        str(pairs_meta_rd.get("path", "")).startswith("j_lens.synthesize_from_words")
        or str(prov_meta_rd.get("made_by", "")).startswith("j_lens.synthesize_from_words")
    )
    unigram_pos_words = _parse_word_list(str(pairs_meta_rd.get("b_side", ""))) or None if is_unigram_file else None
    pr_readout["readiness"] = assess_steering_readiness(
        v_pr_eff, v_enc=v_enc_eff, readout=pr_readout, pos_words=unigram_pos_words,
        is_unigram_synthesis=is_unigram_file, family=family, bundle=b,
    )
    if prompt is not None and str(prompt).strip():
        pr_readout["prompt_coupling"] = analyze_prompt_coupling(
            v_pr_eff, prompt, readout=pr_readout, family=family,
            erasure_vr=erasure_vr_t, erasure_diag=erasure_diag_t, bundle=b,
        )
    return out


def decode_recipe(
    steps: Sequence[Mapping[str, Any]],
    *,
    family: str | None = None,
    scale: float = DEFAULT_STEER_SCALE,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
    top_k: int = 8,
    hold_words: str | Sequence[str] | None = None,
    alpha: float = 1.0,
    prompt: str | os.PathLike | None = None,
    return_tensors: bool = False,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    a_val = float(alpha)
    if not (0.0 <= a_val <= 2.0):
        raise ValueError(f"alpha must be in [0.0, 2.0], got {alpha}")
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    explicit_family = str(family).strip() if family else None
    resolved_family = explicit_family or "fl2va"

    # Pre-inspect each step so pure v3 mid-layer (5120-d encoder) recipes decode natively in encoder
    # space while legacy post_refiner and mixed recipes stay fully supported.
    loaded_steps: list[dict[str, Any]] = []
    any_midlayer = False
    any_post_refiner = False
    for item in steps:
        src = item["vector"]
        mode = str(item.get("mode", "add")).strip()
        strength = float(item.get("strength", 1.0))
        if isinstance(src, torch.Tensor):
            flat_t = src.detach().to(device="cpu", dtype=torch.float32).flatten()
            if flat_t.numel() == ENCODER_DIM:
                any_midlayer = True
                loaded_steps.append(
                    {
                        "is_midlayer": True,
                        "vec_enc": flat_t,
                        "vec_pr": None,
                        "name": "tensor",
                        "meta": {},
                        "mode": mode,
                        "strength": strength,
                    }
                )
            else:
                any_post_refiner = True
                loaded_steps.append(
                    {
                        "is_midlayer": False,
                        "vec_enc": None,
                        "vec_pr": flat_t,
                        "name": "tensor",
                        "meta": {},
                        "mode": mode,
                        "strength": strength,
                    }
                )
        else:
            src_path = _resolve_vector_path(src, family=resolved_family)
            with safe_open(str(src_path), framework="pt", device="cpu") as sf:
                raw_meta = sf.metadata() or {}
                f_keys = set(sf.keys())
                is_ml = "h3_midlayer_json" in raw_meta and "vector.post_refiner" not in f_keys
                if is_ml:
                    any_midlayer = True
                    ml_meta = json.loads(raw_meta["h3_midlayer_json"])
                    loaded_steps.append(
                        {
                            "is_midlayer": True,
                            "vec_enc": _extract_midlayer_enc_vector(sf, f_keys),
                            "vec_pr": None,
                            "name": src_path.name,
                            "meta": ml_meta if isinstance(ml_meta, Mapping) else {},
                            "mode": mode,
                            "strength": strength,
                        }
                    )
                else:
                    any_post_refiner = True
                    meta_p: dict[str, Any] = {}
                    for k, val in raw_meta.items():
                        try:
                            meta_p[k] = json.loads(val)
                        except Exception:
                            meta_p[k] = val
                    if "vector.post_refiner" not in f_keys:
                        raise KeyError(
                            f"{src_path.name} does not contain tensor 'vector.post_refiner' (available: {list(f_keys)})"
                        )
                    v_pr_s = sf.get_tensor("vector.post_refiner").to(dtype=torch.float32).flatten()
                    v_enc_s = (
                        sf.get_tensor("vector.encoder").to(dtype=torch.float32).flatten()
                        if "vector.encoder" in f_keys
                        else None
                    )
                    loaded_steps.append(
                        {
                            "is_midlayer": False,
                            "vec_enc": v_enc_s,
                            "vec_pr": v_pr_s,
                            "name": src_path.name,
                            "meta": meta_p,
                            "mode": mode,
                            "strength": strength,
                        }
                    )

    if any_midlayer and not any_post_refiner:
        enc_add_terms: list[tuple[str, torch.Tensor]] = []
        enc_hold_steps: list[tuple[str, torch.Tensor, float]] = []
        enc_step_records: list[dict[str, Any]] = []
        for st in loaded_steps:
            v_enc_t = st["vec_enc"]
            assert v_enc_t is not None
            name = str(st["name"])
            mode = str(st["mode"])
            strength = float(st["strength"])
            v64 = v_enc_t.to(dtype=torch.float64)
            v_norm = float(torch.linalg.vector_norm(v64).item())
            enc_step_records.append({"name": name, "mode": mode, "strength": strength})
            if mode == "add":
                enc_add_terms.append((name, (strength * v64).to(dtype=torch.float32)))
            elif mode in ("add_norm_matched", "add_norm_matched_erasure"):
                scale_factor = (1.0 / v_norm) if v_norm > 1e-12 else 0.0
                enc_add_terms.append((name, (strength * scale_factor * v64).to(dtype=torch.float32)))
            elif mode == "hold":
                if not (0.0 <= strength <= 2.0):
                    raise ValueError(f"mode='hold' strength (alpha) must be in [0.0, 2.0], got {strength}")
                enc_hold_steps.append((name, v_enc_t, strength))
            else:
                raise ValueError(
                    f"Unsupported recipe mode {mode!r}; expected 'add', 'add_norm_matched', 'add_norm_matched_erasure', or 'hold'"
                )

        hw_list = _parse_word_list(hold_words)
        if hw_list and a_val > 0.0:
            hw_synth = synthesize_from_words(hw_list, family=_canonical_synth_family(resolved_family), bundle=b)
            enc_hold_steps.append((f"words:{','.join(hw_list)}", hw_synth["vector.encoder"], a_val))

        if not enc_add_terms:
            zero_enc = torch.zeros(ENCODER_DIM, dtype=torch.float32)
            ro_zero = decode_vector(zero_enc, space="encoder", family=resolved_family, bundle=b)
            out_empty_enc: dict[str, Any] = {
                "family": resolved_family,
                "space": "encoder",
                "steps": enc_step_records,
                "hold_words": hw_list,
                "alpha": a_val if enc_hold_steps else 0.0,
                "combined_norm_before_holds": 0.0,
                "combined_norm_after_holds": 0.0,
                "pairwise_interactions": [],
                "readout": ro_zero,
            }
            if return_tensors:
                out_empty_enc["vector.encoder"] = zero_enc
                out_empty_enc["vector.post_refiner"] = torch.zeros(POST_REFINER_DIM, dtype=torch.float32)
            return out_empty_enc

        sum_enc = torch.stack([t.to(dtype=torch.float64) for _, t in enc_add_terms], dim=0).sum(dim=0)
        norm_before_enc = float(torch.linalg.vector_norm(sum_enc).item())
        interactions_enc: list[dict[str, Any]] = []
        for i in range(len(enc_add_terms)):
            for j in range(i + 1, len(enc_add_terms)):
                n_i, v_i = enc_add_terms[i]
                n_j, v_j = enc_add_terms[j]
                vi64, vj64 = v_i.to(dtype=torch.float64), v_j.to(dtype=torch.float64)
                denom = float((torch.linalg.vector_norm(vi64) * torch.linalg.vector_norm(vj64)).item())
                cos_ij = float(torch.dot(vi64, vj64).item() / denom) if denom > 1e-12 else 0.0
                interactions_enc.append(
                    {
                        "pair": (n_i, n_j),
                        "cosine": round(cos_ij, 4),
                        "cross_term_2_si_sj_dot": round(float(2.0 * torch.dot(vi64, vj64).item()), 2),
                    }
                )
        cur_enc_v = sum_enc.to(dtype=torch.float32)
        for _, h_enc, h_alpha in enc_hold_steps:
            cur_enc_v = apply_soft_holds(cur_enc_v, [h_enc], alpha=h_alpha)
        readout_enc = decode_vector(
            cur_enc_v,
            space="encoder",
            family=resolved_family,
            scale=scale,
            min_logprob=min_logprob,
            top_k=top_k,
            bundle=b,
        )
        readout_enc["readiness"] = assess_steering_readiness(
            None,
            v_enc=cur_enc_v,
            readout=readout_enc,
            family=resolved_family,
            bundle=b,
        )
        if prompt is not None and str(prompt).strip():
            readout_enc["prompt_coupling"] = analyze_prompt_coupling(
                None,
                prompt,
                readout=readout_enc,
                family=resolved_family,
                bundle=b,
            )
        out_rec_enc: dict[str, Any] = {
            "family": resolved_family,
            "space": "encoder",
            "steps": enc_step_records,
            "hold_words": hw_list,
            "alpha": a_val if enc_hold_steps else 0.0,
            "combined_norm_before_holds": round(norm_before_enc, 4),
            "combined_norm_after_holds": readout_enc["norm_after_holds"],
            "pairwise_interactions": interactions_enc,
            "readout": readout_enc,
            "erasure_readout": readout_enc.get("erasure_readout"),
            "readiness": readout_enc["readiness"],
            "prompt_coupling": readout_enc.get("prompt_coupling"),
        }
        if return_tensors:
            out_rec_enc["vector.encoder"] = cur_enc_v
            out_rec_enc["vector.post_refiner"] = (
                _select_j_ref(b, resolved_family).to(dtype=torch.float32) @ cur_enc_v
            ).contiguous()
        return out_rec_enc

    add_terms: list[tuple[str, torch.Tensor]] = []
    add_terms_enc: list[torch.Tensor] = []
    hold_steps: list[tuple[str, torch.Tensor, torch.Tensor | None, float]] = []
    step_records: list[dict[str, Any]] = []

    if explicit_family is None:
        for st in loaded_steps:
            if not st["is_midlayer"]:
                step_fam = str(st["meta"].get("family", "")).strip()
                if step_fam:
                    resolved_family = step_fam
                    explicit_family = resolved_family
                    break
    family = resolved_family

    for st in loaded_steps:
        mode = str(st["mode"])
        strength = float(st["strength"])
        name = str(st["name"])
        meta = st["meta"]
        if st["is_midlayer"]:
            v_enc_step = st["vec_enc"]
            assert v_enc_step is not None
            vec = (_select_j_ref(b, resolved_family).to(dtype=torch.float32) @ v_enc_step).contiguous()
            step_family = resolved_family
            family = resolved_family
        else:
            vec = st["vec_pr"]
            assert vec is not None
            v_enc_step = st["vec_enc"]
            step_family = str(meta.get("family", "")).strip()
            if explicit_family is None and step_family:
                resolved_family = step_family
                explicit_family = resolved_family
            family = resolved_family
        if v_enc_step is None:
            src_jw = select_source_j_wiener_key(b, step_family, meta) if step_family in ("fl2va", "ref2va") else None
            j_w_step = b[src_jw] if src_jw is not None else _select_j_wiener(b, step_family or family)
            w_rec = j_w_step.to(dtype=torch.float32) @ vec.to(dtype=torch.float32)
            if float(torch.linalg.vector_norm(w_rec).item()) > 1e-12:
                v_enc_step = F.normalize(w_rec, dim=0)

        if _canonical_synth_family(family) == "h3_image" and step_family in ("fl2va", "ref2va", "fasth3"):
            vec = project_step_vector_to_h3_image(
                vec,
                v_enc=v_enc_step,
                metadata=meta,
                vec_family=step_family,
                bundle=b,
            )
        v64 = vec.to(dtype=torch.float64)
        v_norm = float(torch.linalg.vector_norm(v64).item())

        step_records.append({"name": name, "mode": mode, "strength": strength})
        if mode == "add":
            add_terms.append((name, (strength * v64).to(dtype=torch.float32)))
            if v_enc_step is not None:
                enc_w = strength * (v_norm / NORM_MATCHED_TARGET) if NORM_MATCHED_TARGET > 0 else strength
                add_terms_enc.append(enc_w * F.normalize(v_enc_step.to(dtype=torch.float64), dim=0))
        elif mode in ("add_norm_matched", "add_norm_matched_erasure"):
            scale_factor = (NORM_MATCHED_TARGET / v_norm) if v_norm > 1e-12 else 0.0
            add_terms.append((name, (strength * scale_factor * v64).to(dtype=torch.float32)))
            if v_enc_step is not None:
                add_terms_enc.append(strength * F.normalize(v_enc_step.to(dtype=torch.float64), dim=0))
        elif mode == "hold":
            if not (0.0 <= strength <= 2.0):
                raise ValueError(f"mode='hold' strength (alpha) must be in [0.0, 2.0], got {strength}")
            hold_steps.append((name, vec, v_enc_step, strength))
        else:
            raise ValueError(
                f"Unsupported recipe mode {mode!r}; expected 'add', 'add_norm_matched', 'add_norm_matched_erasure', or 'hold'"
            )

    hw_list = _parse_word_list(hold_words)
    if hw_list and a_val > 0.0:
        hw_synth = synthesize_from_words(hw_list, family=_canonical_synth_family(family or "fl2va"), bundle=b)
        hold_steps.append((f"words:{','.join(hw_list)}", hw_synth["vector.post_refiner"], hw_synth["vector.encoder"], a_val))

    if not add_terms:
        zero = torch.zeros(POST_REFINER_DIM, dtype=torch.float32)
        zero_enc = torch.zeros(ENCODER_DIM, dtype=torch.float32)
        ro_zero = decode_vector(zero, space="post_refiner", family=resolved_family, bundle=b)
        out_empty: dict[str, Any] = {
            "family": resolved_family, "steps": step_records, "hold_words": hw_list,
            "alpha": a_val if hold_steps else 0.0, "combined_norm_before_holds": 0.0,
            "combined_norm_after_holds": 0.0, "pairwise_interactions": [], "readout": ro_zero,
        }
        if return_tensors:
            out_empty["vector.post_refiner"] = zero
            out_empty["vector.encoder"] = zero_enc
        return out_empty

    sum_vec = torch.stack([t.to(dtype=torch.float64) for _, t in add_terms], dim=0).sum(dim=0)
    norm_before = float(torch.linalg.vector_norm(sum_vec).item())
    interactions: list[dict[str, Any]] = []
    for i in range(len(add_terms)):
        for j in range(i + 1, len(add_terms)):
            n_i, v_i = add_terms[i]
            n_j, v_j = add_terms[j]
            vi64, vj64 = v_i.to(dtype=torch.float64), v_j.to(dtype=torch.float64)
            denom = float((torch.linalg.vector_norm(vi64) * torch.linalg.vector_norm(vj64)).item())
            cos_ij = float(torch.dot(vi64, vj64).item() / denom) if denom > 1e-12 else 0.0
            interactions.append({
                "pair": (n_i, n_j), "cosine": round(cos_ij, 4),
                "cross_term_2_si_sj_dot": round(float(2.0 * torch.dot(vi64, vj64).item()), 2),
            })

    cur_vec = sum_vec.to(dtype=torch.float32)
    cur_enc: torch.Tensor | None = None
    if add_terms_enc:
        sum_enc = torch.stack(add_terms_enc, dim=0).sum(dim=0)
        if float(torch.linalg.vector_norm(sum_enc).item()) > 1e-12:
            cur_enc = F.normalize(sum_enc.to(dtype=torch.float32), dim=0)

    for _, h_vec, h_enc, h_alpha in hold_steps:
        cur_vec = apply_soft_holds(cur_vec, [h_vec], alpha=h_alpha)
        if cur_enc is not None and h_enc is not None:
            cur_enc_held = apply_soft_holds(cur_enc, [h_enc], alpha=h_alpha)
            if float(torch.linalg.vector_norm(cur_enc_held).item()) > 1e-12:
                cur_enc = F.normalize(cur_enc_held, dim=0)

    readout = decode_vector(cur_vec, space="post_refiner", family=resolved_family, scale=scale, min_logprob=min_logprob, top_k=top_k, bundle=b)
    readout["readiness"] = assess_steering_readiness(cur_vec, v_enc=cur_enc, readout=readout, family=resolved_family, bundle=b)
    if prompt is not None and str(prompt).strip():
        readout["prompt_coupling"] = analyze_prompt_coupling(cur_vec, prompt, readout=readout, family=resolved_family, bundle=b)

    out_rec: dict[str, Any] = {
        "family": resolved_family, "steps": step_records, "hold_words": hw_list,
        "alpha": a_val if hold_steps else 0.0, "combined_norm_before_holds": round(norm_before, 4),
        "combined_norm_after_holds": readout["norm_after_holds"], "pairwise_interactions": interactions,
        "readout": readout, "erasure_readout": readout.get("erasure_readout"),
        "readiness": readout["readiness"], "prompt_coupling": readout.get("prompt_coupling"),
    }
    if return_tensors:
        if cur_enc is None:
            cur_enc = F.normalize(_select_j_wiener(b, resolved_family) @ cur_vec, dim=0)
        out_rec["vector.post_refiner"] = cur_vec
        out_rec["vector.encoder"] = cur_enc
    return out_rec


def refiner_singular_vectors(
    *, family: str = "fl2va", top_n: int = 8, top_k_words: int = 6, scale: float = DEFAULT_STEER_SCALE, bundle: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    u_mat, s_vec, _ = torch.linalg.svd(_select_j_ref(b, family).to(dtype=torch.float32), full_matrices=False)
    results: list[dict[str, Any]] = []
    for idx in range(min(int(top_n), u_mat.shape[1])):
        res = decode_vector(u_mat[:, idx], space="post_refiner", family=family, scale=scale, top_k=top_k_words, bundle=b)
        results.append({
            "rank": idx + 1, "singular_value": round(float(s_vec[idx].item()), 4),
            "positive_words": res["positive_words"], "negative_words": res["negative_words"],
            "pos_summary": res["pos_summary"], "neg_summary": res["neg_summary"],
        })
    return results


def synthesize_from_words(
    pos_words: str | Sequence[str],
    neg_words: str | Sequence[str] | None = None,
    *,
    family: str = "fl2va",
    target_norm: float = NORM_MATCHED_TARGET,
    hold_words: str | Sequence[str] | None = None,
    alpha: float = 1.0,
    prompt: str | os.PathLike | None = None,
    bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    a_val = float(alpha)
    if not (0.0 <= a_val <= 2.0):
        raise ValueError(f"alpha must be in [0.0, 2.0], got {alpha}")
    b = dict(bundle) if bundle is not None else load_j_lens_bundle()
    if isinstance(pos_words, str) and ("|||" in pos_words or "->" in pos_words):
        sep = "|||" if "|||" in pos_words else "->"
        lhs_raw, rhs_raw = pos_words.split(sep, 1)
        pos_words = rhs_raw.strip()
        if neg_words is None or (isinstance(neg_words, str) and not neg_words.strip()):
            neg_words = lhs_raw.strip()
    lexicon = load_model2vec_lexicon()
    lex_t2i = lexicon["term_to_idx"] if lexicon is not None else {}

    def _parse_terms_preserving_lexicon(raw_in: str | Sequence[str] | None) -> list[str]:
        if raw_in is None:
            return []
        if not isinstance(raw_in, str):
            return _parse_word_list(raw_in)
        out_t: list[str] = []
        for ch in (c.strip() for c in re.split(r"[,;\n]+", raw_in) if c.strip()):
            norm_ch = re.sub(r"\s+", " ", ch.lower()).strip(".,;:!?\"'()[]{}")
            if " " in norm_ch and norm_ch in lex_t2i:
                out_t.append(norm_ch)
            else:
                out_t.extend(_parse_word_list(ch))
        return out_t

    pos_list = _parse_terms_preserving_lexicon(pos_words)
    if not pos_list:
        raise ValueError("pos_words must contain at least one word")
    explicit_neg = False
    if isinstance(neg_words, str) and neg_words.strip():
        raw_neg_key = neg_words.strip().lower().lstrip("@")
        if raw_neg_key in ("prompt", "prompt_subject"):
            if prompt is not None and str(prompt).strip():
                w2i_auto = b["word_to_idxs"]
                raw_subj = extract_prompt_subject_words(prompt)
                extracted_subj = [w for w in raw_subj if _resolve_word_indices([w], w2i_auto)[0]]
                has_non_live_medium = bool(set(raw_subj) & set(_MEDIUM_KEYWORDS[1:]))
                if "live-action" in raw_subj or not has_non_live_medium:
                    for anchor_w in AGAINST_PRESETS["replace_human"]:
                        if anchor_w not in extracted_subj and _resolve_word_indices([anchor_w], w2i_auto)[0]:
                            extracted_subj.append(anchor_w)
                neg_list = extracted_subj or list(AGAINST_PRESETS["replace_human"])
            else:
                neg_list = list(AGAINST_PRESETS["replace_human"])
            explicit_neg = True
        elif raw_neg_key in AGAINST_PRESETS:
            neg_list = list(AGAINST_PRESETS[raw_neg_key])
            explicit_neg = raw_neg_key != "neutral"
        else:
            expanded_neg: list[str] = []
            for item_n in (p.strip() for p in re.split(r"[,;\n]+", neg_words) if p.strip()):
                preset_k = item_n.lower().lstrip("@")
                if item_n.startswith("@") and preset_k in AGAINST_PRESETS:
                    expanded_neg.extend(AGAINST_PRESETS[preset_k])
                else:
                    expanded_neg.extend(_parse_terms_preserving_lexicon(item_n))
            neg_list = expanded_neg
            explicit_neg = bool(neg_list)
    elif neg_words:
        neg_list = _parse_terms_preserving_lexicon(neg_words)
        explicit_neg = bool(neg_list)
    else:
        neg_list = list(DEFAULT_NEUTRAL_WORDS)

    w2i, m_centered, p_weights, s_p030, j_ref = (
        b["word_to_idxs"], b["M_centered"], b.get("piece_weights"), b["Sigma_49_p030"], _select_j_ref(b, family)
    )
    lex_fam_key = (
        f"post_refiner.{family}" if (lexicon is not None and f"post_refiner.{family}" in lexicon)
        else ("post_refiner.fl2va" if (lexicon is not None and "post_refiner.fl2va" in lexicon) else "")
    )

    def _collect_word_bank(words_in: Sequence[str]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[str], list[str], bool]:
        enc_out: list[torch.Tensor] = []
        pr_out: list[torch.Tensor] = []
        m_out: list[str] = []
        u_out: list[str] = []
        used_lex = False
        for w in words_in:
            if w not in w2i and lexicon is not None and lex_fam_key and w in lex_t2i and "encoder" in lexicon:
                l_idx = lex_t2i[w]
                le, lp = lexicon["encoder"][l_idx], lexicon[lex_fam_key][l_idx]
                if float(torch.linalg.vector_norm(le).item()) > 1e-12 and float(torch.linalg.vector_norm(lp).item()) > 1e-12:
                    enc_out.append(F.normalize(le.to(dtype=torch.float32), dim=0))
                    pr_out.append(F.normalize(lp.to(dtype=torch.float32), dim=0))
                    m_out.append(w)
                    used_lex = True
                    continue
            w_ids, w_m, w_u = _resolve_word_indices([w], w2i)
            if w_ids:
                m_out.extend(w_m)
                rows_m = m_centered[w_ids]
                if p_weights is not None and len(w_ids) > 1:
                    pw = p_weights[w_ids].unsqueeze(-1)
                    wm_vec = F.normalize((rows_m * pw).sum(dim=0) / pw.sum().clamp_min(1e-8), dim=0)
                else:
                    wm_vec = F.normalize(rows_m.mean(dim=0), dim=0)
                we_raw = s_p030 @ wm_vec
                enc_out.append(F.normalize(we_raw, dim=0))
                pr_out.append(F.normalize(j_ref @ we_raw, dim=0))
            else:
                u_out.extend(w_u)
        return enc_out, pr_out, m_out, u_out, used_lex

    pos_enc_list, pos_pr_list, pos_matched, pos_unmatched, pos_used_lex = _collect_word_bank(pos_list)
    if not pos_pr_list:
        raise ValueError(f"None of pos_words {pos_list!r} matched the 24,912-word J-Lens vocabulary (or Model2Vec lexicon)")
    neg_enc_list, neg_pr_list, neg_matched, neg_unmatched, neg_used_lex = _collect_word_bank(neg_list)
    if not neg_pr_list:
        raise ValueError(f"None of neg_words {neg_list!r} matched the 24,912-word J-Lens vocabulary (or Model2Vec lexicon)")

    neg_weight = 0.60 if explicit_neg else 0.35
    if pos_used_lex or neg_used_lex:
        pos_enc_mean = F.normalize(torch.stack(pos_enc_list, dim=0).mean(dim=0), dim=0)
        neg_enc_mean = F.normalize(torch.stack(neg_enc_list, dim=0).mean(dim=0), dim=0)
        pos_pr_mean = F.normalize(torch.stack(pos_pr_list, dim=0).mean(dim=0), dim=0)
        neg_pr_mean = F.normalize(torch.stack(neg_pr_list, dim=0).mean(dim=0), dim=0)
        v_enc = F.normalize(pos_enc_mean - neg_weight * neg_enc_mean, dim=0)
        v_pr = F.normalize(pos_pr_mean - neg_weight * neg_pr_mean, dim=0) * float(target_norm)
        mu_neg: torch.Tensor | None = None
    else:
        mu_pos, _, _, _ = _mean_word_direction(pos_list, w2i, m_centered, p_weights)
        mu_neg, _, _, _ = _mean_word_direction(neg_list, w2i, m_centered, p_weights)
        delta_m = F.normalize(mu_pos - neg_weight * mu_neg, dim=0)
        v_enc_raw = s_p030 @ delta_m
        v_enc = F.normalize(v_enc_raw, dim=0)
        v_pr = F.normalize(j_ref @ v_enc_raw, dim=0) * float(target_norm)

    hold_list = _parse_word_list(hold_words)
    v_hold_pr_unit: torch.Tensor | None = None
    if hold_list and a_val > 0.0:
        h_enc_list, h_pr_list, _, _, h_used_lex = _collect_word_bank(hold_list)
        if h_pr_list:
            if h_used_lex or mu_neg is None:
                neg_enc_ref = F.normalize(torch.stack(neg_enc_list, dim=0).mean(dim=0), dim=0)
                neg_pr_ref = F.normalize(torch.stack(neg_pr_list, dim=0).mean(dim=0), dim=0)
                h_enc_mean = F.normalize(torch.stack(h_enc_list, dim=0).mean(dim=0), dim=0)
                h_pr_mean = F.normalize(torch.stack(h_pr_list, dim=0).mean(dim=0), dim=0)
                v_hold_enc = F.normalize(h_enc_mean - neg_weight * neg_enc_ref, dim=0)
                v_hold_pr = F.normalize(h_pr_mean - neg_weight * neg_pr_ref, dim=0)
            else:
                mu_hold_pos, _, _, _ = _mean_word_direction(hold_list, w2i, m_centered, p_weights)
                mu_hold = F.normalize(mu_hold_pos - neg_weight * mu_neg, dim=0)
                v_hold_enc = F.normalize(s_p030 @ mu_hold, dim=0)
                v_hold_pr = F.normalize(j_ref @ (s_p030 @ mu_hold), dim=0)
            v_hold_pr_unit = v_hold_pr
            v_enc_held = apply_soft_holds(v_enc, [v_hold_enc], alpha=a_val)
            v_pr = apply_soft_holds(v_pr, [v_hold_pr], alpha=a_val)
            if float(torch.linalg.vector_norm(v_pr.to(dtype=torch.float64)).item()) <= 1e-3 * max(1.0, float(target_norm)):
                raise ValueError("hold_words completely cancelled pos_words (residual norm is zero)")
            v_enc = F.normalize(v_enc_held, dim=0)
            v_pr = F.normalize(v_pr, dim=0) * float(target_norm)

    erasure_mu_d: torch.Tensor | None = None
    erasure_vr: torch.Tensor | None = None
    erasure_diag: torch.Tensor | None = None
    if explicit_neg and neg_pr_list:
        u_neg64 = torch.stack([row.to(dtype=torch.float64) for row in neg_pr_list], dim=0)
        if v_hold_pr_unit is not None and a_val > 0.0:
            hu64 = F.normalize(v_hold_pr_unit.to(dtype=torch.float64), dim=0)
            u_neg64 = u_neg64 - min(a_val, 1.0) * (u_neg64 @ hu64).unsqueeze(-1) * hu64.unsqueeze(0)
        _u_s, s_vals, vh_s = torch.linalg.svd(u_neg64, full_matrices=False)
        if s_vals.numel() > 0 and float(s_vals[0].item()) > 1e-9:
            r_keep = min(8, int((s_vals > 1e-6 * s_vals[0]).sum().item()))
            if r_keep >= 1:
                lam_s = 0.15 * float(s_vals[0].item() ** 2)
                s_sq = s_vals[:r_keep] ** 2
                erasure_vr = vh_s[:r_keep].to(dtype=torch.float32).clone().contiguous()
                erasure_diag = (s_sq / (s_sq + lam_s)).clamp(0.0, 1.0).to(dtype=torch.float32).clone().contiguous()
                erasure_mu_d = v_pr.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()

    readout = decode_vector(v_pr, space="post_refiner", family=family, bundle=b)
    if erasure_vr is not None and erasure_diag is not None:
        readout["erasure_readout"] = decode_erasure_payload(
            v_pr, erasure_vr, erasure_diag, erasure_mu_d=erasure_mu_d, v1d_readout=readout, family=family, bundle=b
        )
    readout["readiness"] = assess_steering_readiness(
        v_pr, v_enc=v_enc, readout=readout, pos_words=pos_matched, neg_words=neg_matched, family=family, bundle=b
    )
    if prompt is not None and str(prompt).strip():
        readout["prompt_coupling"] = analyze_prompt_coupling(
            v_pr, prompt, pos_words=pos_matched, readout=readout, family=family,
            already_contrasted=explicit_neg, erasure_vr=erasure_vr, erasure_diag=erasure_diag, bundle=b,
        )
    out_synth: dict[str, Any] = {
        "family": family, "pos_words_matched": pos_matched, "pos_words_unmatched": pos_unmatched,
        "neg_words_matched": neg_matched, "neg_words_unmatched": neg_unmatched, "hold_words": hold_list,
        "alpha": float(alpha) if hold_list else 0.0, "used_model2vec_lexicon": bool(pos_used_lex or neg_used_lex),
        "vector.post_refiner": v_pr, "vector.encoder": v_enc, "readout": readout,
        "erasure_readout": readout.get("erasure_readout"), "readiness": readout["readiness"],
        "prompt_coupling": readout.get("prompt_coupling"),
    }
    if erasure_vr is not None and erasure_diag is not None and erasure_mu_d is not None:
        out_synth["erasure.mu_d"] = erasure_mu_d
        out_synth["erasure.vr"] = erasure_vr
        out_synth["erasure.diag"] = erasure_diag
    return out_synth


def decode_midlayer_stack(
    vectors: Sequence[str | Path],
    *,
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Inspect a stack of v3 mid-layer vectors on CPU for pairwise cosines & Peer-ROS overlap."""
    from . import midlayer as ml

    loaded = [ml.load_midlayer_vector(v) for v in vectors if str(v or "").strip() and str(v).strip() != "none"]
    items: list[dict[str, Any]] = []
    for vec in loaded:
        rt = vec.routing
        m = vec.metadata.get("metrics") if isinstance(vec.metadata.get("metrics"), Mapping) else {}
        items.append(
            {
                "name": vec.name,
                "format": vec.metadata.get("format"),
                "bus": rt.get("bus", "look"),
                "target": vec.default_target(),
                "families": rt.get("families", ["video"]),
                "layers": list(vec.layers),
                "default_strength": rt.get("default_strength", 1.0),
                "default_erasure_strength": rt.get("default_erasure_strength"),
                "snr_peak_layer": m.get("snr_peak_layer"),
                "erasure_layers": list(vec.erasure_layers),
                "erasure_rank": int(vec.erasure_vr.shape[1]) if vec.erasure_vr is not None and vec.erasure_vr.ndim >= 2 else 0,
            }
        )

    per_pair: list[dict[str, Any]] = []
    max_abs_cos = 0.0
    max_erasure_peer_cos = 0.0
    layer_filter = set(int(l) for l in layers) if layers is not None else None
    for i in range(len(loaded)):
        vi = loaded[i]
        ui_map = vi.layer_unit_map()
        for j in range(i + 1, len(loaded)):
            vj = loaded[j]
            uj_map = vj.layer_unit_map()
            shared = sorted(
                l for l in (set(ui_map.keys()) & set(uj_map.keys()))
                if layer_filter is None or l in layer_filter
            )
            cos_vals = [
                float(torch.dot(ui_map[l][0], uj_map[l][0]).item())
                for l in shared
            ]
            mean_c = sum(cos_vals) / len(cos_vals) if cos_vals else 0.0
            max_abs = max((abs(c) for c in cos_vals), default=0.0)
            max_abs_cos = max(max_abs_cos, max_abs)
            per_pair.append(
                {
                    "a": vi.name,
                    "b": vj.name,
                    "shared_layers": len(shared),
                    "mean_cosine": round(mean_c, 4),
                    "max_abs_cosine": round(max_abs, 4),
                }
            )

    erasure_overlaps: list[dict[str, Any]] = []
    for i, vi in enumerate(loaded):
        er_map = vi.layer_erasure_map()
        if not er_map:
            continue
        for j, vj in enumerate(loaded):
            if i == j:
                continue
            uj_map = vj.layer_unit_map()
            peak_cos = 0.0
            peak_layer = None
            for al, (vr_l, dg_l, _bn) in er_map.items():
                if layer_filter is not None and al not in layer_filter:
                    continue
                if al not in uj_map:
                    continue
                u_peer = uj_map[al][0].to(dtype=torch.float32)
                dots = (vr_l @ u_peer).abs() * torch.sqrt(dg_l.clamp(min=0.0))
                val = float(dots.max().item()) if dots.numel() > 0 else 0.0
                if val > peak_cos:
                    peak_cos = val
                    peak_layer = al
            if peak_layer is not None:
                max_erasure_peer_cos = max(max_erasure_peer_cos, peak_cos)
                erasure_overlaps.append(
                    {
                        "eraser": vi.name,
                        "peer": vj.name,
                        "peak_layer": peak_layer,
                        "weighted_cos": round(peak_cos, 4),
                    }
                )

    return {
        "count": len(items),
        "vectors": items,
        "per_pair": per_pair,
        "max_abs_pairwise_cosine": round(max_abs_cos, 4),
        "erasure_overlaps": erasure_overlaps,
        "max_erasure_peer_cos": round(max_erasure_peer_cos, 4),
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X-Ray / J-Lens CPU decoder and word synthesizer.")
    parser.add_argument("vectors", nargs="*", help=".safetensors control vector files to decode.")
    parser.add_argument("--hold", action="append", default=[])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--scale", type=float, default=DEFAULT_STEER_SCALE)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--svd", action="store_true")
    parser.add_argument("--from-words", default="")
    parser.add_argument("--against-words", default="")
    parser.add_argument("--hold-words", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--family", default="fl2va", choices=("fl2va", "ref2va", "h3_image"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        bundle = load_j_lens_bundle()
        if args.from_words.strip() and not args.vectors:
            synth = synthesize_from_words(
                args.from_words, args.against_words.strip() or None, family=args.family,
                hold_words=args.hold_words.strip() or None, alpha=args.alpha,
                prompt=args.prompt.strip() or None, bundle=bundle,
            )
            out = {"family": synth["family"], "readout": synth["readout"]}
            print(json.dumps(out, indent=2) if args.json else f"(+) {synth['readout']['pos_summary']}\n(-) {synth['readout']['neg_summary']}")
            return 0
        if args.svd:
            rows = refiner_singular_vectors(family=args.family, top_n=args.top_k, scale=args.scale, bundle=bundle)
            print(json.dumps(rows, indent=2) if args.json else "\n".join(f"SV {r['rank']}: (+) {r['pos_summary']}" for r in rows))
            return 0
        if not args.vectors:
            parser.error("Provide .safetensors files, --from-words, or --svd.")
        reports = [
            decode_safetensors(v_p, scale=args.scale, top_k=args.top_k, holds=args.hold or None, hold_words=args.hold_words.strip() or None, alpha=args.alpha, prompt=args.prompt.strip() or None, bundle=bundle)
            for v_p in args.vectors
        ]
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2) if args.json else "\n".join(f"{r['file']}: (+) {r['post_refiner']['pos_summary']}" for r in reports))
        return 0
    except (FileNotFoundError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        print(f"xray: error: {exc}", file=sys.stderr)
        return 2

#!/usr/bin/env python3
"""Read-only coverage, split-band redundancy, residual J-Lens triage, and probe-gap audit for Steering v3 banks.

Scans tracked `prompt_bank/control_vectors/` and `prompt_bank/steering_recipes/`, and optionally
includes extra bank/recipe directories named by `H3_EXTRA_CV_DIRS` / `H3_EXTRA_RECIPE_DIRS`
(`h3.env` or environment) when `--include-extra` is passed.

Usage:
    "$PY" bench/audit_steering_coverage.py --include-extra --probe-gaps
"""

from __future__ import annotations

import argparse
import collections
import importlib
import json
import os
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from _lib import bootstrap  # noqa: E402

bootstrap(cpu=True)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from steering import midlayer as ml, recipes as sr, xray  # noqa: E402
from workflows import h3_env  # noqa: E402

TRACKED_CV_DIR = REPO_ROOT / "prompt_bank" / "control_vectors"
TRACKED_RECIPE_DIR = REPO_ROOT / "prompt_bank" / "steering_recipes"

DEFAULT_GAP_PROBES: tuple[tuple[str, str], ...] = (
    ("optics", "35mm anamorphic blue flare night street photography"),
    ("optics", "black and white Leica monochrome high contrast grain"),
    ("optics", "soft diffused overcast Nordic daylight portrait"),
    ("optics", "cool neon motel sign through venetian blinds"),
    ("texture", "weathered oxidized rust flaking paint and pitted limestone"),
    ("texture", "fine frost crystals and beaded condensation droplets on glass"),
    ("texture", "coarse handwoven raw linen slubs and wool fiber weave"),
    ("texture", "unretouched natural skin pores freckles and fine creases"),
    ("world", "blinding harsh high-noon desert midday sun and bleached dust"),
    ("world", "humid tropical jungle canopy dappled green light"),
    ("world", "quiet sunlit cluttered apartment living room morning"),
    ("world", "rain-streaked commuter train window interior twilight"),
    ("subject", "weathered veteran maritime captain on deck"),
    ("subject", "warm neighborhood chef plating food in kitchen"),
    ("expression", "quiet held-back grief looking through window"),
    ("expression", "warmly amused affectionate eye-lock gentle smile"),
    ("action", "two people tense confrontation across a wooden table"),
    ("action", "two people collaborating passing workshop tools in tandem"),
    ("action", "warm unforced reunion embrace and greeting"),
    ("camera", "locked-off static tripod architectural tableau zero shake"),
    ("camera", "slow creeping dolly tension push-in onto face"),
    ("camera", "smooth continuous circling steadicam arc around subject"),
    ("camera", "shallow macro rack focus from hands to eyes"),
    ("guard", "natural realistic motion tempo without jitter or float"),
    ("audio_voice", "dry warm close-mic conversational podcast voice"),
    ("audio_space", "quiet dry apartment room tone with faint distant street"),
    ("audio_foley", "natural footsteps crunching on gravel and wooden floor"),
    ("audio_foley", "soft cotton silk fabric rustle and gentle touch foley"),
)

_WORLD_LOOK_STEMS: frozenset[str] = frozenset(
    {
        "sunken_coral_reef",
        "heavy_blizzard",
        "underwater_submerged",
        "mycelium_fungal_overgrowth",
        "cyberpunk_neon_rain",
        "knitted_wool_world",
        "deli_meat_world",
        "gelatin_aspic_world",
    }
)


def _extra_dirs_from_env(key: str) -> list[Path]:
    """Existing dirs named in `key` (`os.pathsep`/comma-separated, repo-relative allowed) after `h3.env` loads."""
    h3_env.load()
    out: list[Path] = []
    for chunk in str(os.environ.get(key) or "").split(os.pathsep):
        for part in chunk.split(","):
            s = part.strip()
            if not s:
                continue
            p = Path(s).expanduser()
            p = (p if p.is_absolute() else REPO_ROOT / p).resolve()
            if p.is_dir() and p not in out:
                out.append(p)
    return out


def _classify_role(stem: str, bus: str, default_strength: float, default_erasure: float) -> str:
    s = stem.lower()
    b = bus.lower()
    if (
        s.startswith(("hold_", "clean_", "erase_"))
        or s == "de_llm_slop"
        or (abs(default_strength) < 1e-6 and default_erasure > 1e-6)
    ):
        return "guard"
    if s.startswith("intro_"):
        return "intro"
    if s.startswith("subj_"):
        return "subject"
    if s.startswith(("attire_", "wardrobe_")):
        return "wardrobe"
    if s.startswith("expr_"):
        return "expression"
    if s.startswith("tex_"):
        return "texture"
    if s.startswith("env_") or s.endswith("_world") or s in _WORLD_LOOK_STEMS:
        return "world"
    if b == "audio" or s.startswith("aud_"):
        return "audio"
    if b == "motion" or s.startswith(("motion_", "act_", "cataclysm_")):
        return "motion"
    return "optics"


def _norm_vec(t: torch.Tensor) -> torch.Tensor | None:
    f = t.float().reshape(-1)
    n = float(f.norm().item())
    if n <= 1e-8 or not bool(torch.isfinite(f).all()):
        return None
    return f / n


def _load_vectors(include_extra: bool) -> list[dict[str, Any]]:
    h3_env.load()
    mid_dir = ml.midlayer_dir()
    dirs: list[tuple[str, Path]] = [("tracked", TRACKED_CV_DIR)]
    if include_extra:
        dirs.extend(("extra", d) for d in _extra_dirs_from_env("H3_EXTRA_CV_DIRS"))

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tier, folder in dirs:
        for p in sorted(folder.glob("*.toml")):
            stem = p.stem
            if stem in seen:
                continue
            seen.add(stem)
            with open(p, "rb") as f:
                doc = tomllib.load(f)
            vec_tbl = doc.get("vector") or {}
            rt = doc.get("routing") or {}
            bus = str(rt.get("bus") or "look").lower()
            target = str(rt.get("target") or "scene_only").lower()
            fams = tuple(str(x).lower() for x in (rt.get("families") or ()))
            d_str = float(rt.get("default_strength", 1.0))
            d_er = float(rt.get("default_erasure_strength", 0.0))
            quality = str(vec_tbl.get("quality") or vec_tbl.get("description") or "")
            a_side = str(vec_tbl.get("a_side") or "")
            b_side = str(vec_tbl.get("b_side") or "")
            role = _classify_role(stem, bus, d_str, d_er)

            st_path = mid_dir / f"{stem}{ml.MIDLAYER_SUFFIX}"
            mu50 = None
            u_full = None
            u_band_a = None
            u_band_b = None
            metrics: dict[str, Any] = {}
            if st_path.is_file():
                with safe_open(str(st_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                    if "h3_midlayer_json" in meta:
                        parsed = json.loads(meta["h3_midlayer_json"])
                        metrics = parsed.get("metrics") or {}
                    keys = set(sf.keys())
                    if "mu50" in keys:
                        mu50 = _norm_vec(sf.get_tensor("mu50"))
                    if "u_hat" in keys:
                        uh = sf.get_tensor("u_hat").float()
                        u_full = _norm_vec(uh)
                        if uh.ndim == 2 and uh.shape[0] >= 22:
                            u_band_a = _norm_vec(uh[:10])   # L15..24
                            u_band_b = _norm_vec(uh[10:22]) # L25..36

            rows.append(
                {
                    "stem": stem,
                    "tier": tier,
                    "bus": bus,
                    "role": role,
                    "target": target,
                    "families": fams,
                    "quality": quality,
                    "search_doc": f"{stem.replace('_', ' ')} {quality} {b_side}".strip(),
                    "a_side": a_side,
                    "b_side": b_side,
                    "default_strength": d_str,
                    "default_erasure": d_er,
                    "mu50": mu50,
                    "u_full": u_full,
                    "u_band_a": u_band_a,
                    "u_band_b": u_band_b,
                    "split_half": metrics.get("split_half_cos_mid"),
                    "mean_pair": metrics.get("mean_pair_cos_mid"),
                    "hold_loss": metrics.get("hold_max_norm_loss_pct"),
                    "snr_peak": metrics.get("snr_peak_layer"),
                }
            )
    return rows


def _load_recipes(include_extra: bool) -> list[dict[str, Any]]:
    h3_env.load()
    dirs: list[tuple[str, Path]] = [("tracked", TRACKED_RECIPE_DIR)]
    if include_extra:
        dirs.extend(("extra", d) for d in _extra_dirs_from_env("H3_EXTRA_RECIPE_DIRS"))
    reg = sr.load_module_registry()

    rows: list[dict[str, Any]] = []
    for tier, folder in dirs:
        for p in sorted(folder.glob("*.toml")):
            with open(p, "rb") as f:
                doc = tomllib.load(f)
            mod_tbl = doc.get("module") or {}
            mod_id = str(mod_tbl.get("id") or f"recipe/{p.stem}")
            fams = tuple(str(x).lower() for x in (mod_tbl.get("families") or ()))
            vec_stems: set[str] = set()
            aux_refs: set[str] = set()
            for c in doc.get("composition") or ():
                ref = str(c.get("ref") or "")
                if ref.startswith("concept/"):
                    vec_stems.add(ref.split("/", 1)[1])
                elif ref:
                    aux_refs.add(ref)
            for s in doc.get("encoder_steers") or ():
                v = str(s.get("vector") or "")
                if v:
                    vec_stems.add(sr._norm_vec_key(v))
            if mod_id in reg:
                try:
                    res = sr.resolve_modules([mod_id], registry=reg, family="fl2va")
                    for st in res.encoder_steers:
                        vec_stems.add(sr._norm_vec_key(st.vector))
                except Exception:
                    pass
            has_rig = bool(doc.get("rig")) or any(r.startswith("rig/") for r in aux_refs)
            has_route = bool(doc.get("route")) or any(r.startswith("route/") for r in aux_refs)
            lang = doc.get("language") or {}
            has_lang = bool(lang.get("hidden_preamble") or lang.get("prompt_addon")) or any(
                r.startswith("lens/") for r in aux_refs
            )
            rows.append(
                {
                    "stem": p.stem,
                    "tier": tier,
                    "id": mod_id,
                    "families": fams,
                    "vecs": sorted(vec_stems),
                    "has_rig": has_rig,
                    "has_route": has_route,
                    "has_lang": has_lang,
                }
            )
    return rows


def _residual_summary(
    vec_a: torch.Tensor,
    vec_b: torch.Tensor,
    bundle: dict[str, Any],
    *,
    top_k: int = 4,
) -> tuple[float, str]:
    """Decode `r = mu_B - (mu_B . mu_A) * mu_A` via J-Lens to reveal B's orthogonal remainder."""
    dot = float(torch.dot(vec_a, vec_b).item())
    resid = vec_b - dot * vec_a
    r_norm = float(resid.norm().item())
    if r_norm <= 1e-4:
        return 0.0, "(collinear)"
    rep = xray.decode_vector(
        resid / r_norm,
        space="encoder",
        family="fl2va",
        top_k=top_k,
        bundle=bundle,
    )
    words = [str(item.get("word") or "") for item in (rep.get("positive_words") or ()) if item.get("word")]
    return round(r_norm, 3), (", ".join(words[:top_k]) if words else "(no strong tokens)")


def _run_probe_gaps(vecs: list[dict[str, Any]]) -> None:
    """Measure retrieval blind spots using offline `app/static_search.py` (`blink-8M` + `shimmer`)."""
    app_dir = REPO_ROOT / "app"
    if not app_dir.is_dir():
        print("\n=== PROBE GAPS ===\nSkipped: app/ directory not found.")
        return
    if "h3_studio" not in sys.modules:
        pkg = types.ModuleType("h3_studio")
        pkg.__path__ = [str(app_dir)]
        sys.modules["h3_studio"] = pkg
    static_search = importlib.import_module("h3_studio.static_search")

    engine = static_search.get_hybrid_static_engine()
    if not engine.available:
        print("\n=== PROBE GAPS ===\nSkipped: local static embedding weights (blink-8M/shimmer) unavailable.")
        return

    docs = [v["search_doc"] for v in vecs]
    sig = tuple(v["stem"] for v in vecs)
    print("\n=== RETRIEVAL PROBE GAPS (blink-8M dense cos, sorted weakest first) ===")
    scored: list[tuple[float, str, str, str, float]] = []
    for facet, query in DEFAULT_GAP_PROBES:
        dense, sparse, _meta = engine.score_query("audit_coverage_bank", sig, docs, query)
        if dense is None or len(dense) == 0:
            continue
        best_idx = int(dense.argmax())
        best_d = float(dense[best_idx])
        best_s = float(sparse[best_idx]) if sparse is not None and len(sparse) > best_idx else 0.0
        scored.append((best_d, facet, query, vecs[best_idx]["stem"], best_s))
    scored.sort(key=lambda x: x[0])
    for best_d, facet, query, stem, best_s in scored:
        flag = "GAP " if best_d < 0.35 else ("THIN" if best_d < 0.45 else "OK  ")
        print(f"  [{flag}] dense={best_d:.3f} sparse={best_s:.2f} | {facet:11s} | {query} -> {stem}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only H3 Steering v3 coverage, redundancy, and J-Lens residual triage.")
    parser.add_argument("--include-extra", action="store_true", help="Include dirs from H3_EXTRA_CV_DIRS / H3_EXTRA_RECIPE_DIRS.")
    parser.add_argument("--uhat-threshold", type=float, default=0.72, help="Flag pairs with |u_hat cos| >= threshold.")
    parser.add_argument("--mu50-threshold", type=float, default=0.75, help="Flag pairs with |mu50 cos| >= threshold.")
    parser.add_argument("--recipe-jaccard", type=float, default=0.60, help="Flag recipe pairs with vector Jaccard >= threshold.")
    parser.add_argument("--max-pairs", type=int, default=35, help="Maximum vector pairs to print.")
    parser.add_argument("--no-residual-jlens", action="store_true", help="Skip orthogonal-residual J-Lens decoding.")
    parser.add_argument("--probe-gaps", action="store_true", help="Run general probe queries through blink-8M/shimmer.")
    args = parser.parse_args(argv)

    vecs = _load_vectors(args.include_extra)
    recs = _load_recipes(args.include_extra)
    tiers = ("tracked", "extra") if args.include_extra else ("tracked",)

    n_compiled = sum(1 for v in vecs if v["mu50"] is not None)
    print(f"=== H3 STEERING COVERAGE AUDIT ({'tracked+extra' if args.include_extra else 'tracked'}) ===")
    print(f"Vectors: {len(vecs)} ({n_compiled} compiled) | Recipes: {len(recs)}")
    for t in tiers:
        vt = [v for v in vecs if v["tier"] == t]
        rt = [r for r in recs if r["tier"] == t]
        img_r = sum(1 for r in rt if "h3_image" in r["families"])
        print(f"  {t:8s}: vectors={len(vt):3d} recipes={len(rt):3d} (h3_image_recipes={img_r})")

    # 1. Granularity x Tier Matrix
    roles = ("optics", "texture", "wardrobe", "world", "subject", "expression", "intro", "motion", "audio", "guard")
    print("\n=== ROLE x TIER MATRIX (VECTORS) ===")
    print(f"  {'role':12s} | " + " | ".join(f"{t:>7s}" for t in tiers) + " | total")
    print("  " + "-" * (22 + 10 * len(tiers)))
    for role in roles:
        counts = [sum(1 for v in vecs if v["tier"] == t and v["role"] == role) for t in tiers]
        print(f"  {role:12s} | " + " | ".join(f"{c:7d}" for c in counts) + f" | {sum(counts):5d}")

    # 2. Vector Reuse Concentration (Monopoly Index)
    usage: collections.Counter[str] = collections.Counter()
    for r in recs:
        for st in r["vecs"]:
            usage[st] += 1
    for m in sr.BUILT_IN_RECIPES.values():
        for step in m.composition:
            if step.ref.startswith("concept/"):
                usage[step.ref.split("/", 1)[1]] += 1
    for m in sr.BUILT_IN_MACRO_PRESETS.values():
        for st in m.strips:
            usage[st.vector] += 1
    unused = sum(1 for v in vecs if usage[v["stem"]] == 0)
    print(f"\n=== VECTOR REUSE CONCENTRATION (unused={unused}/{len(vecs)}) ===")
    for stem, cnt in usage.most_common(12):
        print(f"  {cnt:3d}x  {stem}")

    # 3. Split-band u_hat + mu50 Near-Duplicate Triage + Optional Residual J-Lens
    idx = [i for i, v in enumerate(vecs) if v["mu50"] is not None and v["u_full"] is not None]
    mat_mu = torch.stack([vecs[i]["mu50"] for i in idx])
    mat_uf = torch.stack([vecs[i]["u_full"] for i in idx])
    has_bands = all(vecs[i]["u_band_a"] is not None and vecs[i]["u_band_b"] is not None for i in idx)
    mat_ba = torch.stack([vecs[i]["u_band_a"] for i in idx]) if has_bands else None
    mat_bb = torch.stack([vecs[i]["u_band_b"] for i in idx]) if has_bands else None

    sim_mu = mat_mu @ mat_mu.T
    sim_uf = mat_uf @ mat_uf.T
    sim_ba = (mat_ba @ mat_ba.T) if mat_ba is not None else None
    sim_bb = (mat_bb @ mat_bb.T) if mat_bb is not None else None

    flagged: list[tuple[float, float, float, float | None, float | None, dict[str, Any], dict[str, Any]]] = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            cu = float(sim_uf[a, b].item())
            cm = float(sim_mu[a, b].item())
            if abs(cu) >= args.uhat_threshold or abs(cm) >= args.mu50_threshold:
                ca = float(sim_ba[a, b].item()) if sim_ba is not None else None
                cb = float(sim_bb[a, b].item()) if sim_bb is not None else None
                flagged.append((max(abs(cu), abs(cm)), cu, cm, ca, cb, vecs[idx[a]], vecs[idx[b]]))
    flagged.sort(key=lambda x: x[0], reverse=True)

    bundle = None
    if not args.no_residual_jlens and flagged and xray.bundle_available():
        try:
            bundle = xray.load_j_lens_bundle()
        except Exception as exc:
            print(f"\n[warn] J-Lens bundle unavailable ({exc}); skipping residual decode.")

    print(
        f"\n=== SPLIT-BAND NEAR-DUPLICATES (|u_hat|>={args.uhat_threshold:.2f} or |mu50|>={args.mu50_threshold:.2f}): "
        f"{len(flagged)} pair(s) ==="
    )
    for _, cu, cm, ca, cb, va, vb in flagged[: max(1, args.max_pairs)]:
        band_txt = f" L15-24={ca:+.2f} L25-36={cb:+.2f}" if (ca is not None and cb is not None) else ""
        resid_txt = ""
        if bundle is not None and va["mu50"] is not None and vb["mu50"] is not None:
            rn, rwords = _residual_summary(va["mu50"], vb["mu50"], bundle)
            resid_txt = f" | B\\A(r={rn:.2f}): {rwords}"
        print(
            f"  [{va['tier'][0]}-{vb['tier'][0]}] u={cu:+.3f} mu50={cm:+.3f}{band_txt} | "
            f"{va['stem']}({usage[va['stem']]}) <-> {vb['stem']}({usage[vb['stem']]}){resid_txt}"
        )

    # 4. Exact & Near-Duplicate Recipes
    rec_pairs: list[tuple[float, int, dict[str, Any], dict[str, Any], list[str], list[str]]] = []
    for i in range(len(recs)):
        sa = set(recs[i]["vecs"])
        if not sa:
            continue
        for j in range(i + 1, len(recs)):
            sb = set(recs[j]["vecs"])
            if not sb:
                continue
            inter = sa & sb
            jacc = len(inter) / len(sa | sb)
            if jacc >= args.recipe_jaccard:
                rec_pairs.append((jacc, len(inter), recs[i], recs[j], sorted(sa - sb), sorted(sb - sa)))
    rec_pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    exact_cnt = sum(
        1
        for jacc, _, ra, rb, _, _ in rec_pairs
        if abs(jacc - 1.0) < 1e-9
        and (ra["has_rig"], ra["has_route"], ra["has_lang"]) == (rb["has_rig"], rb["has_route"], rb["has_lang"])
    )
    print(f"\n=== RECIPE OVERLAP (Jaccard >= {args.recipe_jaccard:.2f}): {len(rec_pairs)} pair(s), exact clones={exact_cnt} ===")
    for jacc, ni, ra, rb, only_a, only_b in rec_pairs[:25]:
        flags_a = f"rig={int(ra['has_rig'])},rt={int(ra['has_route'])},lg={int(ra['has_lang'])}"
        flags_b = f"rig={int(rb['has_rig'])},rt={int(rb['has_route'])},lg={int(rb['has_lang'])}"
        extra_diff = f" | onlyA={only_a} onlyB={only_b}" if (only_a or only_b) else ""
        print(f"  [{ra['tier'][0]}-{rb['tier'][0]}] J={jacc:.2f} (n={ni}) {ra['stem']}({flags_a}) <-> {rb['stem']}({flags_b}){extra_diff}")

    # 5. Coherence & Hold-Loss Tails
    print("\n=== COHERENCE & HOLD-LOSS TAILS ===")
    by_sh = sorted([v for v in vecs if v["split_half"] is not None], key=lambda v: float(v["split_half"]))
    print("  Lowest split_half_cos_mid:")
    for v in by_sh[:8]:
        print(f"    [{v['tier']:7s}] sh={float(v['split_half']):.3f} pair={float(v['mean_pair'] or 0):.3f} hold={float(v['hold_loss'] or 0):.2f}% | {v['stem']}")
    by_mp = sorted([v for v in vecs if v["mean_pair"] is not None], key=lambda v: float(v["mean_pair"]))
    print("  Lowest mean_pair_cos_mid:")
    for v in by_mp[:8]:
        print(f"    [{v['tier']:7s}] pair={float(v['mean_pair']):.3f} sh={float(v['split_half'] or 0):.3f} hold={float(v['hold_loss'] or 0):.2f}% | {v['stem']}")
    by_hl = sorted([v for v in vecs if v["hold_loss"] is not None], key=lambda v: float(v["hold_loss"]), reverse=True)
    print("  Highest hold_max_norm_loss_pct:")
    for v in by_hl[:8]:
        print(f"    [{v['tier']:7s}] hold={float(v['hold_loss']):.2f}% sh={float(v['split_half'] or 0):.3f} pair={float(v['mean_pair'] or 0):.3f} | {v['stem']}")

    if args.probe_gaps:
        _run_probe_gaps(vecs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
